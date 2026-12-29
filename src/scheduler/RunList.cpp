#include "RunList.h"

#include <anira/abi/export.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

#include "../engines/Adapter.h"
#include "../utils/RealtimeSanitizer.h"
#include "Actor.h"
#include "SessionElement.h"

namespace anira::scheduler {

namespace {

/// The models a pick found every instance of busy, passed over for the rest of the pick: a
/// thread giving one back looks at the list behind its release (RunList::any_startable).
class BusyModels {
public:
    bool contains(const engine::Loaded* model) const noexcept {
        return std::find(m_models.begin(), m_models.begin() + m_count, model) !=
               m_models.begin() + m_count;
    }
    /// Whether it could note `model`: a pick that cannot note another model gives up (its unit
    /// is dropped; the release of an instance of a model noted or not posts for what then may
    /// start).
    bool note(const engine::Loaded* model) noexcept {
        if (m_count == m_models.size()) { return false; }
        m_models[m_count++] = model;
        return true;
    }

private:
    std::array<const engine::Loaded*, 16> m_models{};
    size_t m_count = 0;
};

/// Whether a session of `priority` whose next chunk is due at `deadline_ns` goes before the one
/// chosen so far: the higher priority, then the earlier deadline; a tie keeps the one chosen.
bool goes_before(int32_t priority,
                 int64_t deadline_ns,
                 int32_t chosen_priority,
                 int64_t chosen_deadline_ns) noexcept {
    if (priority != chosen_priority) { return priority > chosen_priority; }
    return deadline_ns < chosen_deadline_ns;
}

/// Whether the offer `ref` still names an unclaimed chunk of `session` (the driver thread has not
/// claimed it, the session runs): only then may the inference threads claim it.
bool offer_is_open(const SessionElement& session, const ChunkRef& ref) noexcept {
    return session.offer_chunk(ref.m_entry, ref.sequence()) != nullptr;
}

// The offers' test seams (RunList::num_offers_served, num_offers_dropped,
// set_offer_claimed_seam): file-scope statics, not inline static members, which GCC would bind
// STB_GNU_UNIQUE (see Core).
std::atomic<uint64_t> s_num_offers_served{0};
std::atomic<uint64_t> s_num_offers_dropped{0};
std::atomic<void (*)(void*)> s_offer_claimed_seam{nullptr};
std::atomic<void*> s_offer_claimed_context{nullptr};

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

void RunList::set_offer_claimed_seam(void (*seam)(void* context), void* context) noexcept {
    s_offer_claimed_context.store(context, std::memory_order::release);
    s_offer_claimed_seam.store(seam, std::memory_order::release);
}

/// A read section on one reader's slot: its word odd from the constructor to the destructor.
/// The opening store is sequentially consistent, ahead of every load of the table and its
/// entries (the grace period's loads pair with it); the closing one a release, behind every
/// access of the section.
class RunList::Section {
public:
    Section(const RunList& list, Reader reader) noexcept
        : m_reader(reader.m_slot)
        , m_opened(m_reader->m_section.load(std::memory_order::relaxed) + 1) {
        m_reader->m_section.store(m_opened, std::memory_order::seq_cst);
        m_table = list.m_table.load(std::memory_order::seq_cst);
    }
    ~Section() { m_reader->m_section.store(m_opened + 1, std::memory_order::release); }
    Section(const Section&) = delete;
    Section& operator=(const Section&) = delete;
    Section(Section&&) = delete;
    Section& operator=(Section&&) = delete;

    /// The table published when the section opened; null while the list never had a session.
    const Table* table() const noexcept { return m_table; }

    /// The session `entry` names, or null: read once per look.
    static SessionElement* session_of(const Entry* entry) noexcept {
        return entry->m_session.load(std::memory_order::seq_cst);
    }

private:
    ReaderSlot* m_reader;
    uint64_t m_opened;
    const Table* m_table = nullptr;
};

RunList::RunList() = default;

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

bool RunList::take(Reader reader, Taken& out) noexcept {
    // One read section per pick, on the caller's slot.
    const Section section(*this, reader);
    if (section.table() == nullptr) { return false; }
    const Table& table = *section.table();
    {
        const size_t count = table.m_entries.size();
        if (count == 0) { return false; }
        const size_t start = m_turn.fetch_add(1, std::memory_order::relaxed) % count;
        BusyModels busy;
        // Every attempt below that does not take a chunk either finds a model busy (noted, at
        // most once per model), or lost a race to another thread, which took the chunk, or let
        // a session go whose chunk another thread took, or dropped a stale offer: the bound only
        // keeps a pick finite under a storm of them.
        const size_t attempts = (2 * count) + 16;
        for (size_t attempt = 0; attempt < attempts; ++attempt) {
            SessionElement* chosen = nullptr;
            ChunkRef chosen_ref;
            uint64_t chosen_head = 0;
            for (size_t i = 0; i < count; ++i) {
                SessionElement* const session =
                    Section::session_of(table.m_entries[(start + i) % count]);
                if (session == nullptr) { continue; }
                const Actor& actor = session->m_actor;
                if (actor.one_at_a_time() && actor.held()) { continue; }
                uint64_t head = 0;
                ChunkRef ref;
                if (!actor.peek(head, ref)) { continue; }
                if (ref.m_model != nullptr && busy.contains(ref.m_model)) { continue; }
                if (chosen == nullptr || goes_before(actor.priority(),
                                                     ref.m_deadline_ns,
                                                     chosen->m_actor.priority(),
                                                     chosen_ref.m_deadline_ns)) {
                    chosen = session;
                    chosen_ref = ref;
                    chosen_head = head;
                }
            }
            if (chosen == nullptr) { return false; }
            Actor& actor = chosen->m_actor;
            if (actor.one_at_a_time()) {
                // The hold first: from it on this thread alone pops the session's ring, so its
                // head is the chunk to run (in order), and nobody runs another chunk of it.
                if (!actor.try_hold()) { continue; }
                if (!actor.peek(chosen_head, chosen_ref)) {
                    actor.let_go();
                    continue;
                }
                chosen->m_active_inferences->fetch_add(1, std::memory_order::seq_cst);
                static_cast<void>(actor.pop(chosen_head));
                out = Taken{.m_session = chosen, .m_entry = chosen_ref.m_entry, .m_held = true};
                return true;
            }
            // A stale offer (its chunk claimed by the driver thread, or its session not running)
            // is popped and dropped, and the list looked at again.
            if (chosen_ref.offer() && !offer_is_open(*chosen, chosen_ref)) {
                if (actor.pop(chosen_head)) { note_offer_dropped(); }
                continue;
            }
            // An instance of the chunk's model before the chunk: never a chunk in hand without
            // one.
            uint32_t instance = 0;
            if (chosen_ref.m_model != nullptr && !chosen_ref.m_model->try_claim(instance)) {
                if (!busy.note(chosen_ref.m_model)) { return false; }
                continue;
            }
            // In flight before the pop, inside this read section: a release that takes the
            // session out of the list waits for the section, then for the count.
            chosen->m_active_inferences->fetch_add(1, std::memory_order::seq_cst);
            bool taken = actor.pop(chosen_head);
#ifdef ANIRA_TEST_SEAMS
            if (taken && chosen_ref.offer()) {
                if (void (*const seam)(void*) =
                        s_offer_claimed_seam.load(std::memory_order::acquire);
                    seam != nullptr) {
                    seam(s_offer_claimed_context.load(std::memory_order::acquire));
                }
            }
#endif
            if (taken && chosen_ref.offer()) {
                // The chunk is the inference threads' from this claim on; the driver thread
                // may have claimed it between the look above and the pop.
                taken = chosen->m_struct_pool[chosen_ref.m_entry]->m_completion.claim_for_pool(
                    chosen_ref.sequence());
                if (!taken) { note_offer_dropped(); }
            }
            if (!taken) {
                chosen->m_active_inferences->fetch_sub(1, std::memory_order::release);
                // Given back inside this pick, whose scan goes on behind the release: the look
                // a release owes (any_startable) is this pick's own.
                if (chosen_ref.m_model != nullptr) { chosen_ref.m_model->release(instance); }
                continue;
            }
            out = Taken{.m_session = chosen,
                        .m_entry = chosen_ref.m_entry,
                        .m_offer = chosen_ref.offer(),
                        .m_model = chosen_ref.m_model,
                        .m_instance = instance};
            return true;
        }
        // Out of attempts with a chunk perhaps startable: this pick's unit goes back to the
        // count (no wake: the thread looks again at its next turn), so that a chunk whose post
        // this pick consumed is not left without one; a let-go above, after which this pick's
        // own look is its only one, needs it.
        add_units(1);
        return false;
    }
}

bool RunList::any_startable(Reader reader) const noexcept {
    const Section section(*this, reader);
    if (section.table() == nullptr) { return false; }
    const Table& table = *section.table();
    {
        for (const Entry* const entry : table.m_entries) {
            SessionElement* const session = Section::session_of(entry);
            if (session == nullptr) { continue; }
            const Actor& actor = session->m_actor;
            if (actor.one_at_a_time() && actor.held()) { continue; }
            uint64_t head = 0;
            ChunkRef ref;
            if (!actor.peek(head, ref)) { continue; }
            if (ref.offer() && !offer_is_open(*session, ref)) { continue; }
            if (ref.m_model != nullptr && ref.m_model->free_instances() == 0) { continue; }
            return true;
        }
        return false;
    }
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
