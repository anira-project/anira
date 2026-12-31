#include "RunList.h"

#include <anira/abi/export.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

#include "../engines/Adapter.h"
#include "../utils/AtomicMax.h"
#include "../utils/RealtimeSanitizer.h"
#include "Actor.h"
#include "JobTable.h"
#include "Reserve.h"
#include "SessionElement.h"

namespace anira::scheduler {

namespace {

/// Whether a session of `priority` whose next chunk is due at `deadline_ns` goes before the one
/// chosen so far: the higher priority, then the earlier deadline; a tie keeps the one chosen.
bool goes_before(int32_t priority,
                 int64_t deadline_ns,
                 int32_t chosen_priority,
                 int64_t chosen_deadline_ns) noexcept {
    if (priority != chosen_priority) { return priority > chosen_priority; }
    return deadline_ns < chosen_deadline_ns;
}

/// Whether `session` has work, a chunk on its ring or one running, for the fair share's floor
/// (RunList::take): its running count read on either side of the ring's, so that a session whose
/// job ends as the next one is pushed, or whose next job is taken as the look reads its ring,
/// still reads busy (two reads that agree on idle saw it idle in between).
bool has_work(const SessionElement& session) noexcept {
    const std::atomic<int>& running = *session.m_active_inferences;
    if (running.load(std::memory_order::seq_cst) > 0) { return true; }
    if (!session.m_actor.empty()) { return true; }
    return running.load(std::memory_order::seq_cst) > 0;
}

/// Whether the offer `ref` still names an unclaimed chunk of `session` (the driver thread has not
/// claimed it, the session runs): only then may the inference threads claim it.
bool offer_is_open(const SessionElement& session, const ChunkRef& ref) noexcept {
    return session.offer_chunk(ref.m_entry, ref.sequence()) != nullptr;
}

/// The ring head of `session` that a thread could start now, read into `head` and `ref`: none
/// while a thread holds a session whose chunks run one at a time, none for an empty ring, none
/// for an Async job while every chunk of its session's pool runs one (the thread that gives one
/// back looks at the list behind its release), none for an Async job while the Hard reserve
/// (`reserve`, when the job would run on a thread that serves REALTIME work) leaves no place
/// (likewise), none while every instance of the head's model is busy (likewise), and none for a
/// job of several windows whose last window a pick claimed and has not popped yet (that pick's
/// look behind its pop reads the head behind it). An offer's own check (offer_is_open) is the
/// caller's.
bool head_may_start(const SessionElement& session,
                    uint64_t& head,
                    ChunkRef& ref,
                    const Reserve* reserve) noexcept {
    const Actor& actor = session.m_actor;
    if (actor.one_at_a_time() && actor.held()) { return false; }
    if (!actor.peek(head, ref)) { return false; }
    if (ref.several_windows() && !session.jobs().windows_left(ref.m_entry, ref.generation())) {
        return false;
    }
    if (ref.job() && session.free_job_chunks() == 0) { return false; }
    if (ref.job() && reserve != nullptr && !reserve->may_take()) { return false; }
    return ref.m_model == nullptr || ref.m_model->free_instances() > 0;
}

/// What a pick took for an Async job (ChunkRef::job): the ticket's slot and generation and the
/// windows it claimed beside the chunk the pick claimed for it.
Taken taken_job(SessionElement* session,
                const ChunkRef& ref,
                const WindowClaim& windows,
                uint32_t chunk,
                engine::Loaded* model,
                uint32_t instance,
                bool held,
                Owed owed) noexcept {
    return Taken{.m_session = session,
                 .m_entry = chunk,
                 .m_job = true,
                 .m_ticket_slot = ref.m_entry,
                 .m_job_generation = ref.generation(),
                 .m_window_claim = windows,
                 .m_model = model,
                 .m_instance = instance,
                 .m_held = held,
                 .m_owed = owed};
}

/// The windows a pick claims of the job at a ring's head, on the chunk of the pool it claimed for
/// it: the next one of a job of several (ChunkRef::k_several_windows, JobTable::claim_windows), the
/// one window of every other job. A claim of none takes nothing (the job's last window went to
/// another pick, which pops it).
WindowClaim claim_windows(SessionElement& session, const ChunkRef& ref, uint32_t chunk) noexcept {
    if (!ref.several_windows()) { return WindowClaim{.m_first = 0, .m_count = 1, .m_last = true}; }
    return session.jobs().claim_windows(ref.m_entry,
                                        ref.generation(),
                                        *session.m_struct_pool[chunk]);
}

#ifdef ANIRA_TEST_SEAMS
std::atomic<void (*)(void*, RunList::PickSeamPoint)> s_pick_seam{nullptr};
std::atomic<void*> s_pick_context{nullptr};

void pick_seam(RunList::PickSeamPoint point) noexcept {
    if (void (*const seam)(void*, RunList::PickSeamPoint) =
            s_pick_seam.load(std::memory_order::acquire);
        seam != nullptr) {
        seam(s_pick_context.load(std::memory_order::acquire), point);
    }
}

std::atomic<void (*)(void*, const SessionElement&)> s_scan_seam{nullptr};
std::atomic<void*> s_scan_context{nullptr};

void scan_seam(const SessionElement& session) noexcept {
    if (void (*const seam)(void*, const SessionElement&) =
            s_scan_seam.load(std::memory_order::acquire);
        seam != nullptr) {
        seam(s_scan_context.load(std::memory_order::acquire), session);
    }
}
#endif

// The offers' counters (RunList::num_offers_served, num_offers_dropped): file-scope statics, not
// inline static members, which GCC would bind STB_GNU_UNIQUE (see Core).
std::atomic<uint64_t> s_num_offers_served{0};
std::atomic<uint64_t> s_num_offers_dropped{0};

}  // namespace

uint64_t RunList::num_offers_served() noexcept {
    return s_num_offers_served.load(std::memory_order::relaxed);
}

uint64_t RunList::num_offers_dropped() noexcept {
    return s_num_offers_dropped.load(std::memory_order::relaxed);
}

void RunList::note_offer_served() noexcept {
#ifdef ANIRA_TEST_SEAMS
    s_num_offers_served.fetch_add(1, std::memory_order::relaxed);
#endif
}

void RunList::note_offer_dropped() noexcept {
#ifdef ANIRA_TEST_SEAMS
    s_num_offers_dropped.fetch_add(1, std::memory_order::relaxed);
#endif
}

void RunList::set_pick_seam(void (*seam)(void* context, PickSeamPoint point),
                            void* context) noexcept {
#ifdef ANIRA_TEST_SEAMS
    // A removal clears the seam alone: a pick that loaded the old seam ahead of it loads its
    // context behind it (pick_seam's two loads), so the context stays, and the remover's grace
    // period (Core::synchronize_run_lists) ends that pick before what it names dies.
    if (seam == nullptr) {
        s_pick_seam.store(nullptr, std::memory_order::release);
        return;
    }
    s_pick_context.store(context, std::memory_order::release);
    s_pick_seam.store(seam, std::memory_order::release);
#else
    static_cast<void>(seam);
    static_cast<void>(context);
#endif
}

void RunList::set_scan_seam(void (*seam)(void* context, const SessionElement& session),
                            void* context) noexcept {
#ifdef ANIRA_TEST_SEAMS
    // As set_pick_seam: a removal clears the seam alone and keeps the context.
    if (seam == nullptr) {
        s_scan_seam.store(nullptr, std::memory_order::release);
        return;
    }
    s_scan_context.store(context, std::memory_order::release);
    s_scan_seam.store(seam, std::memory_order::release);
#else
    static_cast<void>(seam);
    static_cast<void>(context);
#endif
}

/// A read section on one reader's slot: its word odd from the constructor to the destructor.
/// It opens with a compare-and-swap from the even word it read, sequentially consistent, ahead
/// of every load of the table and its entries (the grace period's loads pair with it), and closes
/// with a release store behind every access of the section. The slot has one user at a time; a
/// second caller of one thread object at once (two host threads calling
/// anira_inference_thread_execute on it, or one beside its own loop) finds the word odd, or loses
/// the swap, and opens nothing: it reads nothing (open() false), so the grace period never misses
/// a reader that a second user's close would have hidden.
class RunList::Section {
public:
    Section(const RunList& list, Reader reader) noexcept : m_reader(reader.m_slot) {
        uint64_t closed = m_reader->m_section.load(std::memory_order::relaxed);
        if ((closed & 1U) != 0 ||
            !m_reader->m_section.compare_exchange_strong(closed,
                                                         closed + 1,
                                                         std::memory_order::seq_cst,
                                                         std::memory_order::relaxed)) {
            return;
        }
        m_opened = closed + 1;
        m_table = list.m_table.load(std::memory_order::seq_cst);
    }
    ~Section() {
        if (open()) { m_reader->m_section.store(m_opened + 1, std::memory_order::release); }
    }
    Section(const Section&) = delete;
    Section& operator=(const Section&) = delete;
    Section(Section&&) = delete;
    Section& operator=(Section&&) = delete;

    /// Whether this caller opened the section (another user of the slot was not inside).
    bool open() const noexcept { return m_opened != 0; }

    /// The table published when the section opened; null while the list never had a session,
    /// and when the section is not open.
    const Table* table() const noexcept { return m_table; }

    /// The session `entry` names, or null: read once per look.
    static SessionElement* session_of(const Entry* entry) noexcept {
        return entry->m_session.load(std::memory_order::seq_cst);
    }

private:
    ReaderSlot* m_reader;
    uint64_t m_opened = 0;  ///< the odd word this section opened, 0 while not open
    const Table* m_table = nullptr;
};

RunList::RunList(Order order) : m_order(order) {}

RunList::~RunList() = default;

void RunList::grace_period() const noexcept {
    for (const std::unique_ptr<ReaderSlot>& reader : m_owned_readers) {
        const uint64_t seen = reader->m_section.load(std::memory_order::seq_cst);
        if ((seen & 1U) == 0) { continue; }
        // Inside a section that may have read what the caller changed: until it ends. A pick
        // takes microseconds. Natively the caller sleeps between two looks; on WebAssembly it
        // spins (the browser's main thread, which runs a page's control entries, may not block,
        // see Core::wait_until_unused).
        while (reader->m_section.load(std::memory_order::acquire) == seen) {
#ifndef __EMSCRIPTEN__
            std::this_thread::sleep_for(std::chrono::microseconds(1));
#endif
        }
    }
}

void RunList::add(SessionElement& session) {
    const std::scoped_lock lock(m_mutex);
    Entry* entry = nullptr;
    for (const std::unique_ptr<Entry>& owned : m_owned_entries) {
        if (!owned->m_in_use) {
            entry = owned.get();
            break;
        }
    }
    if (entry == nullptr) {
        // A table with one entry more, every allocation ahead of its publication: a throw leaves
        // the list as it was.
        auto made = std::make_unique<Entry>();
        auto table = std::make_unique<Table>();
        if (m_current != nullptr) {
            table->m_entries.reserve(m_current->m_entries.size() + 1);
            table->m_entries = m_current->m_entries;
        }
        table->m_entries.push_back(made.get());
        m_owned_entries.reserve(m_owned_entries.size() + 1);
        entry = made.get();
        m_owned_entries.push_back(std::move(made));
        m_table.store(table.get(), std::memory_order::seq_cst);
        // The old table is freed once no section may still read it.
        const std::unique_ptr<Table> old = std::exchange(m_current, std::move(table));
        grace_period();
    }
    entry->m_in_use = true;
    // A fair-share session starts at the floor: as far ahead as the sessions that ran meanwhile
    // are behind, never ahead of them for the time it was away.
    if (m_order == Order::FairShare) {
        session.m_actor.lift_vtime(m_floor.load(std::memory_order::relaxed));
    }
    entry->m_session.store(&session, std::memory_order::seq_cst);
    m_size.fetch_add(1, std::memory_order::relaxed);
}

void RunList::remove(SessionElement& session) noexcept {
    const std::scoped_lock lock(m_mutex);
    for (const std::unique_ptr<Entry>& owned : m_owned_entries) {
        if (owned->m_session.load(std::memory_order::relaxed) != &session) { continue; }
        // Cleared, then the grace period: a section either sees the entry cleared or is waited
        // for. The entry is free for the next add() behind it.
        owned->m_session.store(nullptr, std::memory_order::seq_cst);
        grace_period();
        owned->m_in_use = false;
        m_size.fetch_sub(1, std::memory_order::relaxed);
        return;
    }
}

void RunList::synchronize() noexcept {
    const std::scoped_lock lock(m_mutex);
    grace_period();
}

RunList::Aside::Aside(RunList& list, SessionElement& session) noexcept
    : m_list(list), m_session(session) {
    const std::scoped_lock lock(list.m_mutex);
    for (const std::unique_ptr<Entry>& owned : list.m_owned_entries) {
        if (owned->m_session.load(std::memory_order::relaxed) != &session) { continue; }
        // Cleared, then the grace period, as remove() does; the entry stays in use (no add()
        // takes it), so putting the session back needs nothing.
        owned->m_session.store(nullptr, std::memory_order::seq_cst);
        list.grace_period();
        m_entry = &owned->m_session;
        return;
    }
}

RunList::Aside::~Aside() {
    if (m_entry == nullptr) { return; }
    const std::scoped_lock lock(m_list.m_mutex);
    // Sequentially consistent: a thread's look behind a release that reads the session back sees
    // the ring as the control step left it, and the caller's post behind this store pairs with a
    // look that read it away.
    m_entry->store(&m_session, std::memory_order::seq_cst);
}

RunList::Reader RunList::acquire_reader() {
    const std::scoped_lock lock(m_mutex);
    if (!m_spare_readers.empty()) {
        const Reader reader = m_spare_readers.back();
        m_spare_readers.pop_back();
        return reader;
    }
    // Room for every slot's return ahead of its making: release_reader() never allocates.
    m_spare_readers.reserve(m_owned_readers.size() + 1);
    m_owned_readers.reserve(m_owned_readers.size() + 1);
    m_owned_readers.push_back(std::make_unique<ReaderSlot>());
    return Reader(m_owned_readers.back().get());
}

void RunList::release_reader(Reader reader) noexcept {
    if (!reader) { return; }
    const std::scoped_lock lock(m_mutex);
    m_spare_readers.push_back(reader);
}

bool RunList::take(Reader reader, Taken& out, Reserve* reserve) noexcept {
    out = Taken{};
    // One read section per pick, on the caller's slot. A second user of the slot at once takes
    // nothing, and owes the unit it came with.
    const Section section(*this, reader);
    if (!section.open()) {
        out.m_owed = Owed::UnitToASleeper;
        return false;
    }
    if (section.table() == nullptr) { return false; }
    const Table& table = *section.table();
    const size_t count = table.m_entries.size();
    if (count == 0) { return false; }
    const size_t start = m_turn.fetch_add(1, std::memory_order::relaxed) % count;
    // Whether this pick owes a unit for a chunk it made startable that its scan may not take
    // (Owed::Unit), also when it takes another chunk.
    bool owes = false;
    // The model of an instance this pick gave back after a lost race: owed for unless the chunk
    // the pick takes next runs on it, one of the same model (behind the race's winner, which
    // holds an instance of the same model, its release looks at the list). A held chunk claims
    // no model; a second lost race on another model owes for the first one's.
    const engine::Loaded* released = nullptr;
    // Whether what this pick gave back may serve the other class's work (Taken::m_owed_across):
    // an instance of an Async load, a place of the reserve on the NORMAL list.
    bool owes_across = false;
    bool released_async = false;
    // Whether the instance given back inside this pick is owed for, the chunk the pick takes
    // next running on `next_model`; an Async load's is owed to the other class too. Evaluated
    // whatever the pick owes already (charge_released), so that the across mark is never skipped.
    const auto owed_for_released = [&released](const engine::Loaded* next_model) noexcept {
        return released != nullptr && released != next_model;
    };
    const auto charge_released = [&](const engine::Loaded* next_model) noexcept {
        if (!owed_for_released(next_model)) { return; }
        owes = true;
        owes_across = owes_across || released_async;
    };
    const auto owed = [&owes]() noexcept { return owes ? Owed::Unit : Owed::Nothing; };
    // Whatever it takes, a pick whose scan saw another session whose chunk may start owes the
    // unit it came with: that unit may have stood for the other chunk (RunList.h: the posts),
    // one pushed behind another pick's read of its ring (that pick then drops its own unit for
    // the chunk this one took), or one whose push's look comes behind this pick's claim and posts
    // nothing. Spurious when the other chunk has a unit of its own (a stale offer's session
    // counts too); inference threads' posts are capped (InferenceThread::owe_unit).
    const auto owe_for_others = [&owes](size_t startable) noexcept {
        if (startable > 1) { owes = true; }
    };
    const auto owed_across = [&owes, &owes_across]() noexcept { return owes && owes_across; };
    // Every attempt below that does not take a chunk lost a race to another thread: the last
    // free instance of a model the scan read free, the chunk, or the hold of a session whose
    // chunk another holder took; or it dropped a stale offer. The bound only keeps a pick finite
    // under a storm of them.
    const size_t attempts = (2 * count) + 16;
    for (size_t attempt = 0; attempt < attempts; ++attempt) {
        SessionElement* chosen = nullptr;
        ChunkRef chosen_ref;
        uint64_t chosen_head = 0;
        // A fair-share list's floor at this scan, the chosen session's virtual time counted
        // from it, and the least virtual time of the sessions with work (queued or running).
        const uint64_t floor =
            m_order == Order::FairShare ? m_floor.load(std::memory_order::relaxed) : 0;
        uint64_t chosen_vtime = 0;
        uint64_t active_min = UINT64_MAX;
        // The sessions whose chunk may start at this scan, the chosen one among them.
        size_t startable = 0;
        for (size_t i = 0; i < count; ++i) {
            SessionElement* const session =
                Section::session_of(table.m_entries[(start + i) % count]);
            if (session == nullptr) { continue; }
            if (m_order == Order::FairShare && has_work(*session)) {
                active_min = std::min(active_min, session->m_actor.vtime());
            }
            uint64_t head = 0;
            ChunkRef ref;
            const bool may_start = head_may_start(*session, head, ref, reserve);
#ifdef ANIRA_TEST_SEAMS
            scan_seam(*session);
#endif
            if (!may_start) { continue; }
            ++startable;
            if (m_order == Order::FairShare) {
                // The session furthest behind in virtual time, one below the floor counted at
                // the floor; a tie keeps the first in turn.
                const uint64_t vtime = std::max(session->m_actor.vtime(), floor);
                if (chosen == nullptr || vtime < chosen_vtime) {
                    chosen = session;
                    chosen_ref = ref;
                    chosen_head = head;
                    chosen_vtime = vtime;
                }
                continue;
            }
            if (chosen == nullptr || goes_before(session->m_actor.priority(),
                                                 ref.m_deadline_ns,
                                                 chosen->m_actor.priority(),
                                                 chosen_ref.m_deadline_ns)) {
                chosen = session;
                chosen_ref = ref;
                chosen_head = head;
            }
        }
        if (chosen == nullptr) {
            // An instance of an Async load given back inside this pick: the scan was its look on
            // this list, but the other class's list, whose Async handlers may share the load
            // (D26), was not looked at. Owed there.
            if (released != nullptr && released_async) {
                owes = true;
                owes_across = true;
            }
            out.m_owed = owed();
            out.m_owed_across = owed_across();
            return false;
        }
#ifdef ANIRA_TEST_SEAMS
        pick_seam(PickSeamPoint::Chosen);
#endif
        Actor& actor = chosen->m_actor;
        // The chosen session, counted at the floor when it was below (back from idle), is
        // charged from there; the floor rises to the least virtual time of the sessions with
        // work, never lowered (the kernel's minimum virtual time): a session's own running chunk
        // keeps it from passing that session.
        if (m_order == Order::FairShare) {
            actor.lift_vtime(floor);
            if (active_min != UINT64_MAX) { detail::raise_to(m_floor, active_min); }
        }
        if (actor.one_at_a_time()) {
            // The hold first: from it on this thread alone pops the session's ring, so its head
            // is the chunk to run (in order), and nobody runs another chunk of it.
            if (!actor.try_hold()) { continue; }
#ifdef ANIRA_TEST_SEAMS
            pick_seam(PickSeamPoint::Held);
#endif
            if (!actor.peek(chosen_head, chosen_ref)) {
                // Another holder ran the chunk the scan saw. A push that found the session held
                // meanwhile posted nothing; the scan behind this let-go reads its chunk, and this
                // pick takes it, or takes another and owes for it (the scan's count, as every take
                // does), or runs out of attempts and owes; or another holder, whose peek follows
                // the push, takes it; or it may not start, and whoever gives back what it waits
                // for looks.
#ifdef ANIRA_TEST_SEAMS
                pick_seam(PickSeamPoint::FoundEmpty);
#endif
                actor.let_go();
                continue;
            }
            // An Async job runs on a chunk of its session's pool: the holder before this one gave
            // its chunk back ahead of its let-go, so one is free. A claim that fails all the same
            // lets go as behind FoundEmpty: the rescan takes the job or owes for it, or the job may
            // not start and the thread that gives a chunk of the pool back looks.
            uint32_t job_chunk = 0;
            if (chosen_ref.job() && !chosen->claim_job_chunk(job_chunk)) {
                actor.let_go();
                continue;
            }
            // A place of the Hard reserve behind the pool's chunk: lost to another thread since
            // the scan, the chunk goes back and the pick owes for it, as for the hold.
            if (chosen_ref.job() && reserve != nullptr && !reserve->try_claim()) {
                chosen->release_job_chunk(job_chunk);
                actor.let_go();
                owes = true;
                continue;
            }
            // A job's next window (this thread alone claims windows of the held session, so one
            // is left: the scan read the job at the head); the claim of its last one pops it.
            WindowClaim windows{.m_first = 0, .m_count = 1, .m_last = true};
            if (chosen_ref.job()) {
                windows = claim_windows(*chosen, chosen_ref, job_chunk);
                if (windows.m_count == 0) {
                    // No window left (anira's own bug: no other pick claims windows of a held
                    // session): let go as behind FoundEmpty, and owe for the chunk of the pool.
                    if (reserve != nullptr) { reserve->release(); }
                    chosen->release_job_chunk(job_chunk);
                    actor.let_go();
                    owes = true;
                    continue;
                }
            }
            chosen->m_active_inferences->fetch_add(1, std::memory_order::seq_cst);
            if (windows.m_last) { static_cast<void>(actor.pop(chosen_head)); }
            charge_released(nullptr);
            owe_for_others(startable);
            if (chosen_ref.job()) {
                out = taken_job(chosen, chosen_ref, windows, job_chunk, nullptr, 0, true, owed());
                out.m_reserved = reserve != nullptr;
                out.m_owed_across = owed_across();
                return true;
            }
            out = Taken{.m_session = chosen,
                        .m_entry = chosen_ref.m_entry,
                        .m_held = true,
                        .m_owed = owed(),
                        .m_owed_across = owed_across()};
            return true;
        }
        // A stale offer (its chunk claimed by the driver thread, or its session not running) is
        // popped and dropped, and the list looked at again.
        if (chosen_ref.offer() && !offer_is_open(*chosen, chosen_ref)) {
            if (actor.pop(chosen_head)) { note_offer_dropped(); }
            continue;
        }
        // An Async job's chunk of its session's pool first (within its parallel), then an
        // instance of the chunk's model before the chunk: never a chunk in hand without one.
        uint32_t job_chunk = 0;
        if (chosen_ref.job() && !chosen->claim_job_chunk(job_chunk)) {
            // Another thread claimed the last free one since the scan: the next scan reads the
            // session's pool busy.
            continue;
        }
        // The job's place of the Hard reserve, claimed behind the chunk of the pool, goes back
        // with it. A chunk of the pool (and a place) given back inside this pick, after a race it
        // lost: the pick owes a unit for it whatever it takes next (a spurious unit at worst),
        // since a scan that read the pool busy (or the reserve full) meanwhile passed a job over.
        bool reserved = false;
        const auto give_back_job_chunk = [&]() noexcept {
            if (!chosen_ref.job()) { return; }
            if (reserved) {
                reserve->release();
                reserved = false;
                // A place serves the work on the threads that serve REALTIME work: given back by
                // a NORMAL pick riding there, it may let a REALTIME Async job start.
                owes_across = owes_across || m_order == Order::FairShare;
            }
            chosen->release_job_chunk(job_chunk);
            owes = true;
        };
        if (chosen_ref.job() && reserve != nullptr) {
            if (!reserve->try_claim()) {
                // The last place went to another thread since the scan: the next scan reads the
                // reserve full.
                give_back_job_chunk();
                continue;
            }
            reserved = true;
        }
        uint32_t instance = 0;
        if (chosen_ref.m_model != nullptr && !chosen_ref.m_model->try_claim(instance)) {
            // Another thread claimed the last free one since the scan: the next scan reads the
            // model busy.
            give_back_job_chunk();
            continue;
        }
#ifdef ANIRA_TEST_SEAMS
        if (chosen_ref.m_model != nullptr) { pick_seam(PickSeamPoint::Claimed); }
#endif
        // In flight before the pop, inside this read section: a release that takes the session
        // out of the list waits for the section, then for the count.
        chosen->m_active_inferences->fetch_add(1, std::memory_order::seq_cst);
        // A job's window (claim_windows): its last one pops the job, an earlier one leaves it at
        // the head for the next pick. A job of several windows is claimed behind a second look at
        // the head (Actor::still_head): its claim of an earlier window pops nothing, so only that
        // look proves the scan read the head's reference whole (its job, its model). A head moved
        // on, or a claim of none (the last window went to another pick, which pops the job), lost
        // its race: taken nothing, as behind a lost pop.
        WindowClaim windows{.m_first = 0, .m_count = 1, .m_last = true};
        if (chosen_ref.several_windows() && !actor.still_head(chosen_head)) {
            windows.m_count = 0;
        } else if (chosen_ref.job()) {
            windows = claim_windows(*chosen, chosen_ref, job_chunk);
        }
        bool taken = windows.m_count > 0;
        if (taken && windows.m_last) {
            // Of a job of several windows only the claimer of its last one pops it, and its read
            // was the head's (still_head), so its pop holds; every other reference goes to the
            // pick whose pop wins.
            const bool popped = actor.pop(chosen_head);
            assert(popped || !chosen_ref.several_windows());
            taken = popped || chosen_ref.several_windows();
        }
#ifdef ANIRA_TEST_SEAMS
        if (taken && chosen_ref.offer()) { pick_seam(PickSeamPoint::OfferPopped); }
#endif
        if (taken && chosen_ref.offer()) {
            // The chunk is the inference threads' from this claim on; the driver thread may have
            // claimed it between the look above and the pop, or formed a later chunk of the same
            // sequence on another plan in the struct, which the claim completes as zeros while
            // this section still protects the offer's model.
            taken = chosen->claim_offer(chosen_ref.m_entry,
                                        chosen_ref.sequence(),
                                        chosen_ref.m_model) == SessionElement::OfferClaim::Claimed;
            if (!taken) { note_offer_dropped(); }
        }
        if (!taken) {
            chosen->m_active_inferences->fetch_sub(1, std::memory_order::release);
            give_back_job_chunk();
            // An instance given back inside this pick: its look is the scan below.
            if (chosen_ref.m_model != nullptr) {
                chosen_ref.m_model->release(instance);
                charge_released(chosen_ref.m_model);
                released = chosen_ref.m_model;
                released_async = chosen_ref.job();
            }
            continue;
        }
        // The new head behind the pop, when it may start: on another model with a free instance
        // (a plan switched between the two pushes), its push's unit may have gone to a pick that
        // found the old head blocked; an Async job, whatever its model, since its ring has
        // several producers and its push's unit may have gone to a pick that found this head
        // claimed but not yet published (Actor::peek). Either way this pick owes one.
        uint64_t next_head = 0;
        ChunkRef next;
        if (!windows.m_last) {
            // A job of several windows stays at the head behind an earlier window's claim: its
            // next window may start now (a chunk of the pool free, a place of the reserve, an
            // instance of its model), and its submit posted one unit for the job, which this pick
            // consumed. This pick owes the next window's (#346); a next window that may not start
            // yet gets its unit from the look of whoever gives back what it waits for (finish_job).
            if (head_may_start(*chosen, next_head, next, reserve)) { owes = true; }
        } else if (actor.peek(next_head, next) &&
                   (next.job() || next.m_model != chosen_ref.m_model) &&
                   (next.m_model == nullptr || next.m_model->free_instances() > 0) &&
                   (!next.job() || chosen->free_job_chunks() > 0) &&
                   (!next.job() || reserve == nullptr || reserve->may_take())) {
            owes = true;
        }
        charge_released(chosen_ref.m_model);
        owe_for_others(startable);
        if (chosen_ref.job()) {
            out = taken_job(chosen,
                            chosen_ref,
                            windows,
                            job_chunk,
                            chosen_ref.m_model,
                            instance,
                            false,
                            owed());
            out.m_reserved = reserved;
            out.m_owed_across = owed_across();
            return true;
        }
        out = Taken{.m_session = chosen,
                    .m_entry = chosen_ref.m_entry,
                    .m_offer = chosen_ref.offer(),
                    .m_model = chosen_ref.m_model,
                    .m_instance = instance,
                    .m_owed = owed(),
                    .m_owed_across = owed_across()};
        return true;
    }
    // Out of attempts with a chunk perhaps startable: the pick owes the unit it came with, so
    // that a chunk whose post it consumed is not left without one (and for what it gave back).
    owes = true;
    charge_released(nullptr);
    out.m_owed = owed();
    out.m_owed_across = owed_across();
    return false;
}

bool RunList::any_startable(Reader reader, const Reserve* reserve) const noexcept {
    const Section section(*this, reader);
    // A second user of the slot at once cannot look: it answers as if a chunk may start (a
    // spurious unit at worst, never a lost one).
    if (!section.open()) { return true; }
    if (section.table() == nullptr) { return false; }
    for (const Entry* const entry : section.table()->m_entries) {
        const SessionElement* const session = Section::session_of(entry);
        if (session == nullptr) { continue; }
        uint64_t head = 0;
        ChunkRef ref;
        if (!head_may_start(*session, head, ref, reserve)) { continue; }
        if (ref.offer() && !offer_is_open(*session, ref)) { continue; }
        return true;
    }
    return false;
}

void RunList::wake([[maybe_unused]] uint32_t count) noexcept ANIRA_NONBLOCKING {
#if !defined(__EMSCRIPTEN__)
    if (count == 0 || m_units.waiters() == 0) { return; }
    // The one system call of the submitting call, under the realtime group's BLOCKING idle wait
    // while a thread sleeps on the semaphore: outside RealtimeSanitizer's scope, the call alone.
    const detail::RtsanExempt waking;
    static_cast<void>(m_units.wake(count));
#endif
}

}  // namespace anira::scheduler
