#ifndef ANIRA_SCHEDULER_RUNLIST_H
#define ANIRA_SCHEDULER_RUNLIST_H
/*
 * The run list (D15, #337): every prepared session that uses the inference threads, one list
 * per scheduling class (the REALTIME list, every Hard session's and the REALTIME Async ones'; the
 * NORMAL list, the NORMAL Async sessions', #342: RunLists.h), and the semaphore that counts the
 * chunks a thread may start now.
 *
 * The list. Each session is an actor (Actor.h): its own single-producer ring of chunk
 * references. The list itself is a table of entries, each naming a session or none, published
 * through an atomic pointer: a control thread (the core's, under the list's own mutex) puts a
 * session in a free entry at its prepare (add(): a new table, with one entry more, only when no
 * entry is free) and takes it out at its release (remove(): the entry's pointer cleared), and an
 * inference thread reads the table inside a read section that lasts one pick (take()), never the
 * run of a chunk. So no thread that runs chunks takes the list's lock, and a session (with its
 * plan slots and their models, whose pointers a ring's entries carry) is freed only after every
 * pick that could have seen it has ended (the grace period of remove() and synchronize()).
 *
 * The read sections. Every reader reads through a reader slot of its own (acquire_reader()):
 * one word it alone writes, odd while it is inside a section (a sequentially consistent store
 * before it reads the table, a release store behind it). The grace period reads every slot and
 * waits, for each one inside a section, until its word moved on: against the cleared entry
 * (sequentially consistent too), either the reader sees the entry cleared or the grace period
 * sees the reader inside. No allocation behind add(): a release runs in destructors, and a table
 * that only grows (an entry is reused, never freed, while the list lives) leaves remove()
 * nothing to allocate; no thread-local object with a destructor, which would keep libanira
 * mapped past its unload; one store per read, no lookup.
 *
 * The order (Order). A thread takes, of every session whose next chunk it may start now, on the
 * REALTIME list the one of the highest priority, then of the earliest deadline (the chunk at its
 * ring's head), then in turn (a cursor that moves on with every pick names the session the scan
 * starts at, and a tie keeps the first); on the NORMAL list the one furthest behind in its fair
 * share (Actor::vtime), then in turn. A session's own chunks start in the order it formed them
 * (its ring).
 *
 * What may start. Within the session's `parallel`: a session whose chunks run one at a time is
 * held by the thread that runs its chunk (Actor::try_hold) and passed over while held; an Async
 * session's job needs a free chunk of the session's pool of parallel chunks, claimed
 * (SessionElement::claim_job_chunk) before the instance, and, on a thread that serves REALTIME
 * work, a place of the Hard reserve (Reserve.h), claimed behind the chunk of the pool. With an
 * instance of the chunk's model: claimed (engine::Loaded::try_claim) before the chunk is taken,
 * so no chunk ever waits for one in a thread's hand. A hybrid call's offer only while the
 * driver thread has not claimed its chunk: a taken offer claims it for the inference threads
 * (CompletionWord::claim_for_pool) under its formation's sequence; a stale one is popped and
 * dropped.
 *
 * The units (#302's protocol, one semaphore per list: the threads that serve REALTIME work sleep
 * on the REALTIME list's, those that serve NORMAL work alone on the NORMAL list's, and NORMAL
 * work's units go where RunLists::route says). Natively a NativeSemaphore
 * counts the chunks a thread may start now, and a thread that takes a unit looks for one
 * (take()); every unit is posted after the chunk it stands for is on its ring, so a thread that
 * holds a unit finds work, unless a chunk it would have found was taken meanwhile by a thread
 * that needed no unit, or two posts stood for one chunk: then the unit is dropped (a spurious
 * wake, never a lost one). A unit is posted:
 * - by the submitting call, for each chunk it pushed that may start now as the look behind that
 *   push reads it (RunLists::post_for_chunk; each push its own look: an earlier push's says
 *   nothing of a let-go or a release since): a session not held, and a free instance of the
 *   chunk's model. The driver posts nothing more: a pick that takes the chunk between its push
 *   and that look, holding a unit that stood for another chunk, claims the hold or the last
 *   instance, and the look posts nothing; that pick owes its unit instead (below);
 * - by a submit, for its job, always (RunLists::post_for_job): a pick may take the job between
 *   its push and this post, holding a unit that stood for another chunk, which this unit then
 *   stands for; a job that may not start now makes it a spurious one. A job of several windows
 *   (ChunkRef::k_several_windows, #346) is one reference that stays at its ring's head until
 *   the pick of its last window pops it: the pick that takes an earlier window owes the next
 *   window's unit where that window may start now (take()), and a next window that may not start
 *   yet gets its unit from the look of whoever gives back what it waits for (below). A pick that
 *   finds the job cancelled, failed or past its deadline under ANIRA_LATE_DROP (#354) claims every
 *   window left at once (JobTable::claim_windows) and pops it as a last window's pick does: no
 *   next window is left to owe for, and the windows end skipped behind the pick, which gives back
 *   and looks as behind any job;
 * - by a thread behind every chunk it took, once it gave back what the pick took (the instance,
 *   the hold), when a chunk may start now that it finds anywhere on the list (any_startable(),
 *   release-then-look): the chunk its release or let-go made startable, and one whose unit its
 *   own pick consumed, which a push put on a ring while the pick held its session (the push's
 *   look found it held and posted nothing) or which another pick's scan missed (it read that
 *   ring ahead of the push, and the chunk it was posted for was taken: it dropped its unit;
 *   #337; the pick that took another beside it owed for it at once, below: this look is the
 *   backstop). Behind a job likewise: it gives back its session's chunk of the pool, its place of
 *   the reserve and the hold, then looks at both lists; then the instance, and looks again
 *   (InferenceThread::run_job, InferenceThread::look_and_post);
 * - by the control thread, for each place the Hard reserve's limit gains (a Hard session
 *   released or re-prepared with a smaller share, a thread that serves REALTIME work counted in),
 *   and on the new route of NORMAL units for each thread that may sleep there when a thread
 *   object's count in (a host's at its making, a group's at its start) or out (at its
 *   destruction) moves it;
 * - by the control thread, one, behind an Async session it set aside (Aside) to take the queued
 *   jobs of a removed variant off its ring (RunLists::withdraw_jobs, #359): while the session was
 *   away a pick may have taken the unit of one of its jobs and not seen it, and a job's taker may
 *   have given back a chunk of its pool, a place or an instance and looked at a list without it.
 *   A withdrawn job never left the ring, so it holds nothing a pick takes and gives nothing
 *   back, as a job a quiesce ends (Core::quiesce_session). One unit restarts the chain (below):
 *   its taker owes a unit behind its pop for a next job that may start, and each job's taker
 *   looks behind its release.
 * A look posts one unit even when it finds two chunks (the one its release made startable and
 * the one whose unit its pick consumed): the thread that takes it looks behind its own chunk in
 * turn, so the chain reaches every chunk. A thread inside its loop takes the unit itself at its
 * next look: it adds the unit (below the cap) and wakes nobody; a thread outside its loop (a
 * host's execute()) wakes one. A job's taker gives back two things, each followed by a look: its
 * session's chunk of the pool with the hold, and an instance (another handler's chunk may start on
 * it), so it may post two units, the second with a wake. A pick owes a unit too where it gave one
 * back or made a chunk startable that it did not take (Taken::m_owed), and, whatever it took, where
 * its scan saw another session whose chunk may start, or, on the REALTIME list, NORMAL work riding
 * on its semaphore may start (InferenceThread::pick): the unit it came with may have stood for that
 * chunk (#337's follow-up). Two ways: the chunk was pushed behind another pick's read of its ring
 * (a scan is no snapshot, below), and that pick drops its own unit, which stood for the chunk
 * this one took; or the pick took a chunk between its push and the push's look, which then reads
 * the pick's claim (the hold, the last instance) and posts nothing. Spurious when that chunk had
 * a unit of its own. Every unit a thread takes is taken by one atomic read-modify-write of the
 * count, behind the post that stood for the chunk, so the scan behind the take sees that chunk
 * unless another pick took it, and that pick saw it beside the one it took, or took it. An
 * inference thread's post never raises the count above the threads that take units there
 * (InferenceThread::owe_unit): each looks behind every chunk it takes. A Hard chunk whose ring
 * holds an earlier one gets no unit from its push when its session's chunks run one at a time
 * (the holder of the earlier one looks behind its let-go); a job's push posts always.
 * Each pair is a store and a load on either side, all sequentially consistent: a push and the
 * pusher's look at the hold or the instances against a let-go or a release and that thread's
 * look at the list. Either the pusher sees the session free or the instance given back and
 * posts, or the releaser sees the chunk and posts; a let-go inside a pick posts nothing of its
 * own: the pick's rescan behind it sees the chunk, and takes it or owes for it. A scan is no
 * snapshot: it reads one ring after the other, so a pick may miss a chunk pushed behind its read of
 * that ring and find nothing, while the chunk's unit went into a pick that took another; that taker
 * saw the chunk beside its own and owes for it. A post refused at its cap stores nothing: there the
 * chain is the release, the releaser's look, its load of the count (the refusal), a taker's
 * compare-and-swap of one of the units that load counted (NativeSemaphore's take, sequentially
 * consistent), and that taker's scan, all sequentially consistent: the release (a let-go, an
 * instance or a place given back, a chunk of the pool) and every load of the look and of the scan
 * must stay so.
 *
 * WebAssembly: no count. An idle Worker parks on the wake word (InferenceThread::notify_work)
 * and looks at the list each time it wakes.
 */
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "Actor.h"
#include "Reserve.h"

#if !defined(__EMSCRIPTEN__)
#include "../utils/NativeSemaphore.h"
#endif

namespace anira {

class SessionElement;

namespace scheduler {

/// What a pick owes the units' count beside what it took (Taken::m_owed).
enum class Owed : uint8_t {
    /// Nothing.
    Nothing,
    /// A unit: one it gave back (out of attempts), one for a chunk it made startable that its
    /// own scan did not take (a place of the reserve given back after a lost claim, an instance
    /// given back after a lost race unless the chunk it took runs on it, a new head on another
    /// model behind its pop), or
    /// the one it came with, when its scan saw another session whose chunk may start beside the
    /// one it took (RunList.h: the posts). Its caller adds it alone when its own next look comes
    /// at once, and posts it with a wake otherwise (InferenceThread::pick_and_run), never above
    /// the threads that take units there (InferenceThread::owe_unit).
    Unit,
    /// A unit to a sleeper, posted with a wake whatever the caller (below the cap, as every
    /// inference thread's post: InferenceThread::owe_unit): the caller's reader slot had another
    /// user inside a section (a host's execute() beside a loop that is starting), so its own next
    /// look would be refused as well.
    UnitToASleeper,
};

/**
 * @brief What a pick took: a chunk of a session, with what it claimed for it
 */
struct Taken {
    /// The session: alive until the taker gives the session's in-flight count back, which the
    /// pick took inside its read section (SessionElement::m_active_inferences).
    SessionElement* m_session = nullptr;
    /// The chunk's struct (its index in the session's pool); for an Async job the chunk the pick
    /// claimed for it (SessionElement::claim_job_chunk), which the taker gives back.
    uint32_t m_entry = 0;
    /// A hybrid call's offer: the chunk is claimed for the inference threads (claim_for_pool).
    bool m_offer = false;
    /// An Async job (ChunkRef::job): its ticket's slot and generation in the session's job
    /// table (scheduler::JobTable), which the taker runs on the chunk m_entry.
    bool m_job = false;
    uint32_t m_ticket_slot = 0;
    uint32_t m_job_generation = 0;
    /// The job's windows the pick claimed (JobTable::claim_windows): one window, the job's
    /// first, for a job of one window; more than one only where the pick cut a cancelled or
    /// failed job, or one past its deadline under ANIRA_LATE_DROP (its windows from the first on
    /// end without an inference).
    WindowClaim m_window_claim{.m_first = 0, .m_count = 1, .m_last = true};
    /// The model whose instance the pick claimed (null: none claimed) and the instance.
    engine::Loaded* m_model = nullptr;
    uint32_t m_instance = 0;
    /// The pick holds the session (one at a time) and gives the hold back behind the chunk.
    bool m_held = false;
    /// The pick claimed a place of the Hard reserve for the Async chunk (Reserve::try_claim),
    /// which the taker gives back behind it.
    bool m_reserved = false;
    /// What the pick owes the count, whether it took a chunk or not (Owed).
    Owed m_owed = Owed::Nothing;
    /// The unit the pick owes (m_owed) may stand for the other class's work too: the pick gave
    /// back an instance of an Async load (whose handlers may be of both classes, D26), or, on the
    /// NORMAL list, a place of the Hard reserve (which REALTIME Async jobs wait for). Otherwise it
    /// stands for the list's own work (the picked session's next chunk, the unit the pick came
    /// with).
    bool m_owed_across = false;
};

/**
 * @brief One scheduling class's list of sessions and its group semaphore (see the file's
 * comment)
 */
class RunList {
    /// One reader's slot (acquire_reader()): the word of its read sections, on a line of its own.
    struct ReaderSlot {
        alignas(k_false_sharing_span) std::atomic<uint64_t> m_section{0};  ///< odd in a section
    };

public:
    /// A reader slot of the table (acquire_reader()): a handle, cheap to copy; one user at a
    /// time (a second user at once reads nothing: take() and any_startable()). Default-constructed
    /// it is empty.
    class Reader {
    public:
        Reader() = default;
        [[nodiscard]] explicit operator bool() const noexcept { return m_slot != nullptr; }
        /// Whether two handles name one slot.
        [[nodiscard]] bool operator==(const Reader& other) const noexcept = default;

    private:
        friend class RunList;
        explicit Reader(ReaderSlot* slot) noexcept : m_slot(slot) {}
        ReaderSlot* m_slot = nullptr;
    };

    /**
     * @brief The order of a list's picks
     *
     * Priority: the REALTIME list (every Hard handler's and the Async REALTIME handlers'): the
     * highest priority first, within one the earliest deadline, ties in turn. FairShare: the
     * NORMAL list: a weighted fair share as the kernel's fair class weighs nice values; the
     * session furthest behind in virtual time goes next (Actor::vtime, charged by its chunks'
     * run time over its weight), a session below the list's floor (new, or idle meanwhile)
     * counted at the floor, ties in turn. Within one session its chunks start in ring order.
     */
    enum class Order : uint8_t { Priority, FairShare };

    explicit RunList(Order order = Order::Priority);
    ~RunList();
    RunList(const RunList&) = delete;
    RunList& operator=(const RunList&) = delete;
    RunList(RunList&&) = delete;
    RunList& operator=(RunList&&) = delete;

    /// Adds `session` to the list: control thread, under the list's own mutex; allocates
    /// when no entry is free (a new table, published, and the old one freed behind a grace
    /// period). Its actor is prepared (Actor::prepare) and its ring empty; in a fair-share list
    /// its virtual time starts at the list's floor. A throw leaves the list as it was.
    void add(SessionElement& session);

    /**
     * @brief Takes `session` out of the list and waits until no pick that could see it still
     * runs
     *
     * Control thread, under the list's own mutex, never inside a pick; blocks for as long
     * as one pick takes; allocates nothing. Behind it no inference thread pops the session's ring
     * or reads its entries any more: the caller empties the ring itself (Core::release_session,
     * prepare_session) and waits for the chunks taken before (the session's in-flight count).
     */
    void remove(SessionElement& session) noexcept;

    /// Waits until every pick that began before it has ended (control thread, never inside a
    /// pick; allocates nothing): what a ring entry referred to (a plan slot's model) is no longer
    /// read behind it.
    void synchronize() noexcept;

    /**
     * @brief A session set aside: off the list for a control step on its ring, and back in the
     * same entry when the object goes
     *
     * The constructor clears the session's entry and waits for the grace period, as remove()
     * does, but keeps the entry for the session: from there on no pick reads the session's ring,
     * until the destructor names the session in its entry again (sequentially consistent), which
     * allocates nothing and cannot fail. Control thread, under the list's own mutex for each of
     * the two steps, never inside a pick; blocks for as long as one pick takes. A session not on
     * the list is set aside as nothing. What the threads' looks miss meanwhile (a pick that took a
     * unit and did not see the session, a look behind a chunk that read the session away) is the
     * caller's to post for behind it (RunLists::withdraw_jobs).
     */
    class Aside {
    public:
        Aside(RunList& list, SessionElement& session) noexcept;
        ~Aside();
        Aside(const Aside&) = delete;
        Aside& operator=(const Aside&) = delete;
        Aside(Aside&&) = delete;
        Aside& operator=(Aside&&) = delete;

    private:
        RunList& m_list;
        SessionElement& m_session;
        /// The session's entry, cleared; null for a session not on the list.
        std::atomic<SessionElement*>* m_entry = nullptr;
    };

    /**
     * @brief A reader slot of the table, for one reader (an inference thread object) at a time
     *
     * Control thread: a slot given back before (release_reader()), or a new one (allocates; the
     * list keeps every slot it made until it is destroyed, and every grace period reads them
     * all, so the list recycles them). The slot's user passes it to every take() and
     * any_startable(), from one thread at a time, handed over through something that orders the
     * two (a thread's start and join). A second caller on the slot while one is inside reads
     * nothing: take() takes nothing and owes its unit to a sleeper (Owed::UnitToASleeper),
     * any_startable() answers true.
     */
    Reader acquire_reader();

    /// Gives a slot back for the next reader: control thread, once its user is done with it (its
    /// thread joined, or never started); allocates nothing.
    void release_reader(Reader reader) noexcept;

    /**
     * @brief The pick: takes the chunk a thread starts next, if any may start now (see the
     * file's comment)
     *
     * Inference thread. Never waits: a claim that loses a race to another thread looks again,
     * and a session whose chunk may not start now is passed over. Takes the session's in-flight
     * count for the chunk it takes; a stale offer it finds at a ring's head it pops and drops.
     *
     * @param reader The caller's reader slot (acquire_reader())
     * @param out What it took
     * @param reserve The Hard reserve, when the caller serves REALTIME work: an Async chunk it
     *                takes claims a place there (Taken::m_reserved), and one the reserve leaves
     *                no place for may not start; null for a thread that serves NORMAL work
     *                alone
     * @return Whether it took a chunk
     */
    bool take(Reader reader, Taken& out, Reserve* reserve = nullptr) noexcept;

    /**
     * @brief Whether a chunk may start now (a ring's head of a session not held, whose model
     * has a free instance, an offer still open): the look behind an instance's release (see the
     * file's comment)
     *
     * Inference thread, through its reader slot (acquire_reader()); never waits, claims
     * nothing. `reserve`: as take()'s, the Hard reserve where the chunks this look posts for run
     * on threads that serve REALTIME work.
     */
    bool any_startable(Reader reader, const Reserve* reserve = nullptr) const noexcept;

    /// Adds `count` units without waking anybody: a driver thread's call wakes once behind its
    /// last add (wake()). An inference thread adds through add_unit_below(). Nothing on
    /// WebAssembly.
    void add_units([[maybe_unused]] uint32_t count) noexcept ANIRA_NONBLOCKING {
#if !defined(__EMSCRIPTEN__)
        if (count != 0) { m_units.add(count); }
#endif
    }

    /**
     * @brief The wake owed for `count` units added: as many threads asleep on the semaphore as
     * that at most, in one call into the kernel, outside RealtimeSanitizer's scope (the call
     * alone); none and no system call while no thread sleeps there. Nothing on WebAssembly
     * but the wake word's bump (InferenceThread::notify_work), which the caller makes.
     */
    void wake(uint32_t count) noexcept ANIRA_NONBLOCKING;

    /// add_units() of one unit unless `cap` units are posted already (an inference thread's post,
    /// InferenceThread::owe_unit): whether it added one. True on WebAssembly, which counts none.
    bool add_unit_below([[maybe_unused]] uint32_t cap) noexcept ANIRA_NONBLOCKING {
#if !defined(__EMSCRIPTEN__)
        return m_units.add_one_below(cap);
#else
        return true;
#endif
    }

    /// add_units() and wake() in one: the control thread's posts (RunLists::add_hard, a count's
    /// change), uncapped.
    void post(uint32_t count) noexcept ANIRA_NONBLOCKING {
        add_units(count);
        wake(count);
    }

#if !defined(__EMSCRIPTEN__)
    /// Takes a unit if one is posted: false at once otherwise, without a system call.
    bool try_take_unit() noexcept { return m_units.try_acquire(); }

    /// Takes a unit, asleep on the semaphore until one is posted or `until` passes (a loose
    /// deadline: the sleep exists to see a stop, which the semaphore does not count).
    bool take_unit_until(std::chrono::steady_clock::time_point until) noexcept {
        return m_units.try_acquire_until(until, detail::DeadlineAccuracy::Loose);
    }

    /// How many threads are registered on the semaphore (a test seam: an idle thread asleep
    /// there, or about to be).
    uint32_t sleepers() const noexcept { return m_units.waiters(); }

    /// How many wakes called into the kernel (a test seam, counted in a build with tests).
    uint32_t wake_calls() const noexcept { return m_units.wake_calls(); }

    /// How many units are posted and not taken yet (a test seam).
    uint32_t units() const noexcept { return m_units.count(); }
#endif

    /// How many sessions the list holds (a test seam): a count add() and remove() keep, which
    /// reads no table.
    size_t size() const noexcept { return m_size.load(std::memory_order::relaxed); }

    /**
     * @brief The hybrid offers the process's inference threads served and dropped (test seams)
     *
     * Every offer ends in exactly one of the two. num_offers_served() counts the offers whose
     * chunk an inference thread claimed and ran (note_offer_served()); num_offers_dropped() every
     * other one (note_offer_dropped()): dropped by a pick (the chunk claimed by the driver thread
     * already, its session not running, or the claim lost to the driver thread behind the
     * instance's claim), claimed but not run (a chunk of another formation, a reset), or popped
     * by the driver thread itself at the end of its call, which ran every chunk nobody claimed.
     * Counted in a build with tests (ANIRA_TEST_SEAMS), 0 in a build without tests.
     */
    static uint64_t num_offers_served() noexcept;
    static uint64_t num_offers_dropped() noexcept;
    /// The taker of an offer ran its chunk (InferenceThread::run_taken).
    static void note_offer_served() noexcept;
    /// An offer ended without an inference thread running its chunk.
    static void note_offer_dropped() noexcept;

    /// Where take()'s pick seam is called (set_pick_seam()).
    enum class PickSeamPoint : uint8_t {
        Chosen,       ///< the pick's scan chose a session, before any hold or claim
        Held,         ///< the pick took the hold of a session its scan found a chunk on
        FoundEmpty,   ///< ... and then found its ring empty, before it lets go
        Claimed,      ///< the pick claimed an instance of the chunk's model, before its pop
        OfferPopped,  ///< the pick popped an offer, before it claims the offer's chunk
        Scanned,      ///< the pick's scan read a session's ring (the scan seam, set_scan_seam())
    };

    /**
     * @brief A test seam of take(): `seam(context, point)` is called on the picking thread at the
     * points of PickSeamPoint; nullptr removes it
     *
     * The white-box tests act as the threads a pick races: at Held they empty the held ring, as
     * another holder would have, and at FoundEmpty push on it, as a driver thread that finds the
     * session held would; at Claimed they pop the chunk, as the winner of a race for it would; at
     * OfferPopped the driver thread claims the offer's chunk, or forms another in its struct. The
     * seam runs inside the pick's read section: it must not wait for the run list's grace period
     * (a release, a prepare, a removal). Only a build with tests (ANIRA_TEST_SEAMS) calls it; any
     * other build stores nothing. Set while no thread picks. Removed while no thread picks, or
     * while threads pick followed by a grace period (Core::synchronize_run_lists) before what
     * the context names dies: a removal clears the seam and keeps the context, which a pick that
     * loaded the seam ahead of the removal still reads.
     */
    static void set_pick_seam(void (*seam)(void* context, PickSeamPoint point),
                              void* context) noexcept;

    /**
     * @brief A test seam inside take()'s scan: `seam(context, session)` is called on the picking
     * thread behind the scan's read of each session's ring (whether its head may start or not),
     * before the next; nullptr removes it
     *
     * A scan is no snapshot: the white-box tests act there as a driver that pushes onto a ring
     * the scan has read and as the threads that pick meanwhile. As set_pick_seam(): inside the
     * pick's read section, only in a build with tests (ANIRA_TEST_SEAMS), set while no thread
     * picks, removed while none does or followed by a grace period.
     */
    static void set_scan_seam(void (*seam)(void* context, const SessionElement& session),
                              void* context) noexcept;

    /// Where the next pick's scan starts again at the table's first entry (a test seam: a search
    /// that replays its paths reads the sessions in one order). Only while no thread picks.
    void restart_turn() noexcept { m_turn.store(0, std::memory_order::relaxed); }

private:
    /// One entry of the table: the session it names, none while free. Owned by the list, never
    /// freed while it lives, so a table that names it stays valid however old.
    struct Entry {
        std::atomic<SessionElement*> m_session{nullptr};
        bool m_in_use = false;  ///< control side, under m_mutex
    };
    /// The published value: every entry made, in the order made.
    struct Table {
        std::vector<Entry*> m_entries;
    };

    /// Opens a read section on `reader` (the RAII guard of take() and any_startable()).
    class Section;

    /// Waits until every reader inside a section when it began has left it (control thread,
    /// under m_mutex, never inside a section).
    void grace_period() const noexcept;

#if !defined(__EMSCRIPTEN__)
    /// The units: every push adds to the count and idle threads poll it. First, with the table
    /// the picks read; the cursor every pick moves sits behind the control side, more than a
    /// cache line away (no alignment, which would pad the core's state).
    detail::NativeSemaphore m_units{0};
#endif
    /// The published table, read inside a section.
    std::atomic<const Table*> m_table{nullptr};
    /// The control side, under m_mutex: the table published, every entry and every reader slot
    /// made, and the slots given back (release_reader()), with room for every slot made.
    mutable std::mutex m_mutex;
    std::unique_ptr<Table> m_current;
    std::vector<std::unique_ptr<Entry>> m_owned_entries;
    std::vector<std::unique_ptr<ReaderSlot>> m_owned_readers;
    std::vector<Reader> m_spare_readers;
    /// The sessions in the list (size()).
    std::atomic<size_t> m_size{0};
    /// The order of the picks (Order).
    const Order m_order;
    /// A fair-share list's floor: the least virtual time of the sessions with work (a chunk on
    /// their ring or running) at a pick, never lowered (the kernel's minimum virtual time):
    /// where a new or idle session starts.
    std::atomic<uint64_t> m_floor{0};
    /// The cursor of the turn: the session a pick's scan starts at, moved on by every pick.
    mutable std::atomic<uint32_t> m_turn{0};
};

}  // namespace scheduler

}  // namespace anira

#endif  // ANIRA_SCHEDULER_RUNLIST_H
