//! The scope `across_callers`: sealed requests of different batch secrets in
//! one step, and what still never shares one, over the stand-in engine.

use super::*;

/// Callers who join and leave, and the times of the turns.
mod arrivals;
/// Callers who leave, and the answers of those who stay.
mod departures;
/// A row the engine cannot compute, and the answers beside it.
mod failed_row;

/// The key of caller `k`'s sealed batch secret.
fn sealed(k: usize) -> BatchKey {
    BatchKey::Sealed([k as u8 + 1; 32])
}

/// Turns of a millisecond, for the tests that ask nothing of time.
pub(super) const QUICK: TurnTime = times(1_000, 0, 1_000, 0, 0);

const fn times(
    read: u64,
    read_per_1000: u64,
    write: u64,
    write_per_1000: u64,
    page: u64,
) -> TurnTime {
    TurnTime {
        read,
        read_per_1000,
        write,
        write_per_1000,
        page,
    }
}

/// `rig`, its model across callers.
fn across(rig: Rig) -> Rig {
    let model = rig.model.across_callers(QUICK);
    let model = model.expect("a shape that has room");
    Rig { model, ..rig }
}

/// The step thread by hand, told it serves across callers before any join.
fn hand_across(fake: Fake) -> Hand {
    hand_timed(fake, QUICK).0
}

/// [`hand_across`], its turns as long as `turn` says, and what it counts.
fn hand_timed(fake: Fake, turn: TurnTime) -> (Hand, Arc<LateCounts>) {
    let hand = Hand::new(fake);
    let late = Arc::new(LateCounts::default());
    let across = Across {
        turn,
        late: late.clone(),
    };
    hand.to.send(In::AcrossCallers(across)).unwrap();
    (hand, late)
}

/// A stand-in whose steps each last `ms` milliseconds.
fn lasting(ms: u64) -> Fake {
    let mut fake = Fake::new(4, 64, 512, 64);
    fake.delay = Duration::from_millis(ms);
    fake
}

/// The next word of a lane that picks on the device, and when it came.
fn word_at(from: &Receiver<Out>) -> Instant {
    while !matches!(got(from), Out::Word(_)) {}
    Instant::now()
}

/// The next row of a lane that picks on the host.
fn row_of(from: &Receiver<Out>) {
    while !matches!(got(from), Out::Row(_)) {}
}

/// Request `id`, whose lane picks on the host, has its next token.
fn picks(to: &Sender<In>, id: u64) {
    let token = wiped::buf(&[5]);
    let _ = to.send(In::Token { id, token });
}

/// How the tokens of a caller's neighbour come.
#[derive(Debug, Clone, Copy)]
enum Neighbour {
    OnDevice,
    AtOnce,
    /// So many milliseconds after its row.
    After(u64),
    Never,
}

impl Neighbour {
    /// Joins `hand` as request 2, a prompt of 10 and 20 tokens asked for.
    fn joins(self, hand: &Hand) {
        let mode = match self {
            Self::OnDevice => Mode::Device,
            _ => Mode::Host,
        };
        let from = hand.join_as(sealed(1), 2, 10, 20, mode);
        // The channel of the thread closes with the hand if no token comes.
        let to = (!matches!(self, Self::Never)).then(|| hand.to.clone());
        std::thread::spawn(move || {
            for out in from {
                let (Out::Row(_), Some(to)) = (out, &to) else {
                    continue;
                };
                if let Self::After(ms) = self {
                    std::thread::sleep(Duration::from_millis(ms));
                }
                picks(to, 2);
            }
        });
    }
}

/// A caller of 10 tokens and 12 asked for beside `neighbour`, both there from
/// the first step on: when each of its words came.
fn words_beside(neighbour: Neighbour, hand: &Hand) -> Vec<Instant> {
    neighbour.joins(hand);
    let a = hand.join_as(sealed(0), 1, 10, 12, Mode::Device);
    for _ in 0..13 {
        hand.gate.send(()).unwrap();
    }
    (0..12).map(|_| word_at(&a)).collect()
}

/// The most requests one step held over `steps` steps of `hand`.
fn widest(hand: &Hand, steps: usize) -> usize {
    let held = |s: FakeStep| s.holding.iter().flatten().count();
    (0..steps).map(|_| held(hand.step())).max().unwrap_or(0)
}

/// SECURITY: two keys share a step only across callers, and only when both
/// come from a sealed secret. A failure is a request of no secret beside
/// another, or two callers together under a scope that promises one.
#[test]
fn two_keys_may_share_a_step_only_across_callers_and_only_sealed() {
    let (a, b) = (sealed(0), sealed(1));
    let relay = BatchKey::Client([1; 32]);
    let (one, two) = (BatchKey::alone(), BatchKey::alone());
    for key in [a, b, relay, one, two] {
        assert!(may_share(key, key, false) && may_share(key, key, true));
    }
    assert!(may_share(a, b, true) && may_share(b, a, true));
    let apart = [(a, relay), (a, one), (relay, one), (one, two)];
    for (x, y) in apart {
        assert!(
            !may_share(x, y, true) && !may_share(y, x, true),
            "{x:?} {y:?}"
        );
    }
    for (x, y) in apart.into_iter().chain([(a, b)]) {
        assert!(
            !may_share(x, y, false) && !may_share(y, x, false),
            "{x:?} {y:?}"
        );
    }
}

/// Two callers' requests, joined together: in one step across callers, never
/// under the scope of before.
#[test]
fn two_callers_share_a_step_across_callers_and_never_without() {
    for (is_across, want) in [(true, 2), (false, 1)] {
        let fake = || Fake::new(4, 64, 512, 64);
        let hand = if is_across {
            hand_across(fake())
        } else {
            Hand::new(fake())
        };
        let a = hand.join_as(sealed(0), 1, 10, 6, Mode::Device);
        let b = hand.join_as(sealed(1), 2, 10, 6, Mode::Device);
        opened(&a);
        assert_eq!(widest(&hand, 5), want, "across: {is_across}");
        drop((a, b));
    }
}

/// A lane that holds a request of `key`, its prompt not read yet.
fn lane_of(key: BatchKey) -> Lane {
    let (out, _) = std::sync::mpsc::channel();
    Lane {
        id: 0,
        place: None,
        key,
        out,
        mode: Mode::Device,
        prompt: wiped::buf(&[1]),
        budget: 1,
        done: 0,
        live: false,
        left: 1,
        token: None,
        release: false,
        owed_since: None,
        sent: 0,
        taken: Arc::default(),
        seen_taken: 0,
        turns: 0,
        gone: Gone::default(),
    }
}

/// SECURITY: the step's own check stops a batch of keys that may not share,
/// whatever admitted them.
#[test]
fn lanes_of_keys_that_may_not_share_are_no_batch() {
    let lane = |key| Some(lane_of(key));
    let two = [lane(sealed(0)), None, lane(sealed(1))];
    assert!(one_batch(&two, true) && !one_batch(&two, false));
    let third = [lane(sealed(0)), lane(sealed(1)), lane(BatchKey::alone())];
    assert!(!one_batch(&third, true));
    assert!(one_batch(&[None, None], true) && one_batch(&[lane(sealed(0))], false));
}

/// One caller holds a quarter of the lanes, waiting and served together: one
/// more is refused busy with nothing launched, another caller's request takes
/// a lane at once, and the first caller has its place again once it is done.
#[test]
fn one_caller_holds_a_quarter_of_the_lanes() {
    assert_eq!([4, 7, 8, 32].map(share_of), [1, 1, 2, 8]);
    let hand = hand_across(Fake::new(8, 64, 512, 64));
    let first: Vec<_> = (0..2)
        .map(|i| hand.join_as(sealed(0), i, 10, 4, Mode::Device))
        .collect();
    first.iter().for_each(opened);
    let more = hand.join_as(sealed(0), 2, 10, 4, Mode::Device);
    let other = hand.join_as(sealed(1), 3, 10, 4, Mode::Device);
    hand.step();
    assert!(matches!(got(&more), Out::Busy));
    hand.step();
    opened(&other);
    let mut done = 0;
    while done < 2 {
        hand.step();
        let outs = first.iter().flat_map(|f| f.try_iter());
        done += outs.filter(|o| matches!(o, Out::Released(_))).count();
    }
    let again = hand.join_as(sealed(0), 4, 10, 1, Mode::Device);
    let _ = hand.gate.send(());
    let _ = hand.gate.send(());
    opened(&again);
}

/// SECURITY: five requests of one caller, all in the line before any has a
/// lane, take its share of the lanes and the others are refused; the caller
/// who comes after them has a lane.
#[test]
fn requests_that_come_together_take_one_share() {
    let fake = Fake::new(8, 64, 512, 64);
    let began = fake.began.clone();
    let hand = hand_across(fake);
    let first = hand.join_as(sealed(1), 1, 10, 30, Mode::Device);
    // The thread is in a step: what comes now is read together, after it.
    until("the first step", || !began.lock().unwrap().is_empty());
    let many: Vec<_> = (2..7)
        .map(|id| hand.join_as(sealed(2), id, 10, 30, Mode::Device))
        .collect();
    let other = hand.join_as(sealed(3), 7, 10, 30, Mode::Device);
    hand.step();
    hand.step();
    let told: Vec<_> = many.iter().map(got).collect();
    let (taken, refused) = told.split_at(share_of(8));
    assert!(taken.iter().all(|o| matches!(o, Out::Opened)));
    assert!(refused.iter().all(|o| matches!(o, Out::Busy)));
    opened(&other);
    (1..8).for_each(|id| hand.depart(id));
    drop((first, many, other, hand));
}

/// Without the scope, a caller's share is every lane, as before.
#[test]
fn one_caller_holds_every_lane_without_the_scope() {
    let hand = Hand::new(Fake::new(4, 64, 512, 64));
    let all: Vec<_> = (0..4)
        .map(|i| hand.join_as(sealed(0), i, 10, 4, Mode::Device))
        .collect();
    opened(&all[0]);
    hand.step();
    all[1..].iter().for_each(opened);
}

/// SECURITY: across callers, a request of no secret, `/v1`'s among them, is
/// refused before a place, a prompt's reading or a step. A failure is one
/// served, which would empty the batch.
#[test]
fn a_request_of_no_secret_is_refused_before_any_place() {
    let rig = across(Rig::new(Fake::new(4, 64, 512, 64)));
    // Read, a prompt past the class would be refused as such.
    let long = prompt_of(1, 600);
    for key in [BatchKey::alone(), BatchKey::Client([1; 32])] {
        let e = rig
            .model
            .generate_turn_as(
                key,
                &long.as_str().into(),
                &params(4, None),
                None,
                &mut NoSink,
            )
            .expect_err("refused");
        assert!(e.downcast_ref::<SecretRequired>().is_some(), "{e}");
        let (status, said) = crate::server::generate_error(e);
        assert_eq!(status, 400);
        assert!(said.contains("x0ne.batch_secret"), "{said}");
    }
    assert_eq!(rig.model.inspect().unwrap().joins, 0);
    // The TD's own warm-up, which no route reaches, is served.
    let warm = rig.model.generate(&prompt_of(1, 10).as_str().into(), 2);
    assert!(warm.is_ok());
    rig.empty("after the warm-up");
}

/// The same through the TD's sealed route: the refusal reaches the caller as
/// its own sealed 400, which names the field to send, and no step ran.
#[test]
fn a_sealed_request_of_no_secret_is_answered_400() {
    on_a_runtime(60, async {
        let rig = across(Rig::new(Fake::new(4, 64, 512, 64)));
        let seen = rig.seen.clone();
        let td = SealedTd::over(Box::new(rig.model));
        let answer = td.ask(4, 25).await;
        assert_eq!((answer.carried, answer.status), (200, 400));
        assert!(
            answer.content.contains("x0ne.batch_secret"),
            "{}",
            answer.content
        );
        assert!(seen.lock().unwrap().is_empty());
    });
}

/// The place a caller past its share took is given back, and it is told busy.
#[test]
fn past_its_share_a_caller_is_told_busy_and_leaves_no_place_taken() {
    let mut fake = Fake::new(4, 64, 512, 64);
    let (gate, gated) = std::sync::mpsc::channel();
    fake.gate = Some(gated);
    let rig = across(Rig::new(fake));
    std::thread::scope(|scope| {
        let model = &rig.model;
        let ask = |n: u64, max: usize| {
            let text = prompt_of(n, 10);
            model.generate_turn_as(
                sealed(0),
                &text.as_str().into(),
                &params(max, None),
                None,
                &mut NoSink,
            )
        };
        let held = scope.spawn(move || ask(1, 300));
        while rig.entered.load(Ordering::SeqCst) == 0 {
            std::thread::yield_now();
        }
        let second = scope.spawn(move || ask(2, 1));
        // One step at a time: the first request runs long past the second's.
        while !second.is_finished() {
            let _ = gate.send(());
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(!held.is_finished());
        let e = second.join().unwrap().expect_err("past its share");
        assert!(e.downcast_ref::<LineFull>().is_some(), "{e}");
        for _ in 0..400 {
            let _ = gate.send(());
        }
        assert!(held.join().unwrap().is_ok());
    });
    assert_eq!(rig.model.queued.load(Ordering::SeqCst), 0);
}

/// SECURITY: a caller's answer beside other callers' is its answer alone,
/// token for token, over drawn prompts, budgets and seeds; steps do hold
/// several callers. All of them stay: `departures` has callers who leave.
#[test]
fn answers_beside_other_callers_are_their_answers_alone() {
    within(60 * deep() as u64, "answers_beside_other_callers", || {
        let mut shared = 0;
        for seed in 0..(4 * deep()) as u64 {
            let mut rng = crate::prop_kit_tests::Rng::new(0xAC_1854_0000 + seed);
            let drawn: Vec<(String, GenerationParams, usize)> = (0..8)
                .map(|i| {
                    let text = prompt_of(seed * 100 + i, rng.between(1, 150));
                    let picks = rng.chance(1, 2).then(|| rng.below(1000) as u64);
                    (text, params(rng.between(1, 12), picks), i as usize)
                })
                .collect();
            let alone = Rig::wide(Fake::new(1, 64, 512, 64));
            let beside = across(Rig::wide(Fake::new(8, 64, 512, 64)));
            std::thread::scope(|scope| {
                for (text, asked, k) in &drawn {
                    let (alone, beside) = (&alone.model, &beside.model);
                    scope.spawn(move || {
                        let ids = |m: &SessionBatchModel| {
                            m.generate_ids(sealed(*k), &text.as_str().into(), asked, &mut NoSink)
                                .map(|(_, ids)| ids)
                                .unwrap()
                        };
                        assert_eq!(ids(beside), ids(alone), "caller {k}");
                    });
                }
            });
            let widths = beside.model.inspect().unwrap().widths;
            shared += widths[2..].iter().sum::<u64>();
            beside.empty("after its callers");
        }
        assert!(shared > 0, "no step held two callers");
    });
}

/// SECURITY: a caller who leaves takes nothing from its neighbour, whose
/// answer is whole. A failed step stops the batch, as before: every caller is
/// told the same, and nothing of the failure. A row that fails alone is in
/// `failed_row`.
#[test]
fn a_caller_leaves_its_neighbour_whole_and_a_failed_step_tells_all_the_same() {
    let hand = hand_across(Fake::new(4, 64, 512, 64));
    let a = hand.join_as(sealed(0), 1, 10, 4, Mode::Device);
    let b = hand.join_as(sealed(1), 2, 10, 4, Mode::Device);
    opened(&a);
    hand.step();
    opened(&b);
    hand.depart(1);
    let mut words = 0;
    for _ in 0..8 {
        hand.step();
        words += b.try_iter().filter(|o| matches!(o, Out::Word(_))).count();
        if words == 4 {
            break;
        }
    }
    assert_eq!(words, 4, "the neighbour's answer is whole");

    let mut fake = Fake::new(4, 64, 512, 64);
    fake.fail_at = Some((3, "a value of a caller"));
    let hand = hand_across(fake);
    let two = [0, 1].map(|k| hand.join_as(sealed(k), k as u64, 10, 9, Mode::Device));
    for _ in 0..6 {
        let _ = hand.gate.send(());
    }
    for from in two {
        assert!(from.iter().any(|o| matches!(o, Out::Stopped)));
    }
}

/// Every receipt of the model signs what its steps may hold, that of a
/// request alone in them too; and an engine too small to leave three other
/// callers a whole context each is refused before it serves.
#[test]
fn the_scope_is_signed_and_a_small_engine_is_refused() {
    let one = Rig::new(Fake::new(4, 16, 512, 64));
    assert_eq!(one.model.isolation(), Isolation::WITHIN_ONE_CLIENT);
    // A context of 512 is 4 pages: a share of 1 lane and 3 contexts, 16.
    let rig = across(one);
    let signed = rig.model.isolation();
    assert_eq!(signed, Isolation::ACROSS_CLIENTS);
    assert!(signed.requests_batched_across_clients && signed.requests_batched_within_client);
    assert!(!signed.kv_cache_shared_between_requests && !signed.prompt_text_logged);
    // The shape served first: 4 lanes of 8 192 positions, 256 pages.
    across(Rig::new(Fake::new(4, 256, 8192, 512)));
    for (lanes, pages, max_ctx) in [(4, 15, 512), (3, 64, 512), (4, 255, 8192)] {
        let small = Rig::new(Fake::new(lanes, pages, max_ctx, 64))
            .model
            .across_callers(QUICK);
        let why = small.err().expect("refused").to_string();
        assert!(why.contains("at least 4 lanes"), "{why}");
    }
}

/// SECURITY: the time of a turn, from the position of its chunk, what the
/// lanes that answer hold and the pages given back: nothing else is asked.
#[test]
fn the_time_of_a_turn_is_its_lengths_and_counts() {
    let r = times(5_000, 1_000, 300, 20_000, 7);
    let us = Duration::from_micros;
    let lane = |prompt: usize, budget, turns, live, release| {
        let mut lane = lane_of(sealed(0));
        lane.prompt = wiped::buf(&vec![1; prompt]);
        (lane.budget, lane.turns) = (budget, turns);
        (lane.live, lane.release) = (live, release);
        Some(lane)
    };
    // A chunk alone, at its position; a lane between its chunks is no more.
    assert_eq!(r.of(Some(0), &[None]), us(5_000));
    let reads = [lane(600, 9, 0, false, false), None];
    assert_eq!(r.of(Some(512), &reads), us(5_512));
    // Lanes that answer, together: 10 + 4 positions, then 20 + 1 more.
    let two = [lane(10, 9, 4, true, false), lane(20, 9, 1, true, false)];
    assert_eq!(r.of(None, &two[..1]), us(300 + 14 * 20));
    assert_eq!(r.of(Some(1_000), &two), us(6_000 + 300 + 35 * 20));
    // No more positions than were asked for, however many turns.
    let end = [lane(10, 9, 1_000, true, false)];
    assert_eq!(r.of(None, &end), us(300 + 19 * 20));
    // Pages given back: 10 + 119 - 1 positions are 1 page, one more is 2. A
    // turn that reads nothing has its fixed part whoever is there.
    for (budget, pages) in [(119, 1), (120, 2)] {
        let left = [lane(10, budget, 3, true, true), None];
        assert_eq!(r.of(None, &left), us(300 + pages * 7));
        assert_eq!(r.of(Some(0), &left), us(5_000 + pages * 7));
    }
    // Rounded up, and no sum past the type.
    assert_eq!(times(0, 1, 0, 0, 0).of(Some(1), &[]), us(1));
    const MOST: u64 = u64::MAX;
    let most = times(MOST, MOST, MOST, MOST, MOST);
    let all = most.of(Some(usize::MAX), &two);
    assert_eq!(all, us(u64::MAX));
}

/// SECURITY: the times of the turns beside a neighbour are the same whether
/// its tokens are picked on the device, there at once, late, or never.
#[test]
fn the_times_of_the_turns_do_not_say_how_a_neighbour_picks() {
    // A position is 100 us: one token less in a lane would show.
    let turn = times(2_000, 1_000_000, 1_000, 100_000, 0);
    let turns = |neighbour| {
        let (hand, late) = hand_timed(lasting(0), turn);
        words_beside(neighbour, &hand);
        let turns = late.turns.lock().unwrap()[..13].to_vec();
        // Each from the time computed for the one before, to the nanosecond,
        // or from whole turns later where the host made a step late.
        for k in 1..turns.len() {
            let ((before, long), (at, time)) = (turns[k - 1], turns[k]);
            let more = (at - before).checked_sub(BETWEEN_TURNS + time);
            let more = more.expect("a turn starts before the one before it is over");
            let whole = (long + BETWEEN_TURNS).as_nanos();
            assert_eq!(more.as_nanos() % whole, 0, "{neighbour:?}, turn {k}");
        }
        turns.into_iter().map(|(_, time)| time).collect::<Vec<_>>()
    };
    let device = turns(Neighbour::OnDevice);
    let us = Duration::from_micros;
    // Its prompt read, then the caller's own beside it, then both answer.
    assert_eq!(device[..2], [us(2_000), us(2_000 + 1_000 + 1_100)]);
    assert_eq!(device[2], us(1_000 + 1_200 + 1_100));
    assert_eq!(device[12], us(1_000 + 2_200 + 2_100));
    for other in [Neighbour::AtOnce, Neighbour::After(6), Neighbour::Never] {
        assert_eq!(turns(other), device, "{other:?}");
    }
}

/// SECURITY: the turn in which a neighbour's lane is given back lasts its
/// pages more, one such turn, whoever its tokens came from.
#[test]
fn the_turn_that_gives_a_lane_back_lasts_its_pages() {
    // 10 + 20 - 1 positions: one page.
    let turn = times(1_000, 0, 1_000, 0, 500);
    let us = Duration::from_micros;
    for neighbour in [Neighbour::OnDevice, Neighbour::AtOnce, Neighbour::Never] {
        let (hand, late) = hand_timed(lasting(0), turn);
        neighbour.joins(&hand);
        let a = hand.join_as(sealed(0), 1, 10, 50, Mode::Device);
        for _ in 0..4 {
            hand.step();
        }
        hand.depart(2);
        let mut back = Vec::new();
        for at in 4..9 {
            if !hand.step().released.is_empty() {
                back.push(at);
            }
        }
        // The last turn's time is noted once its step returned.
        until("the turns", || late.turns.lock().unwrap().len() >= 9);
        let turns: Vec<_> = late.turns.lock().unwrap().iter().map(|t| t.1).collect();
        let longer: Vec<_> = (2..9).filter(|&k| turns[k] != us(1_000)).collect();
        assert_eq!((back.len(), &longer), (1, &back), "{neighbour:?} {turns:?}");
        assert_eq!(turns[back[0]], us(1_500));
        drop(a);
    }
}

/// A token that is not there when a turn starts is counted, once, and goes
/// into a later step; one that will never come, its caller gone, is not.
#[test]
fn a_token_not_in_time_is_counted_and_goes_into_a_later_step() {
    let (hand, late) = hand_timed(lasting(0), QUICK);
    let counted = || late.tokens.load(Ordering::SeqCst);
    // A lane that picks on the device goes on: every turn has its step.
    let on = hand.join_as(sealed(0), 1, 10, 200, Mode::Device);
    let a = hand.join_as(sealed(1), 2, 10, 9, Mode::Host);
    let lane = loop {
        if let Some((k, ..)) = hand.step().chunk.filter(|c| c.0 != 0) {
            break k;
        }
    };
    row_of(&a);
    for _ in 0..3 {
        assert!(!hand.step().rows.contains(&lane));
        assert_eq!(counted(), 1);
    }
    picks(&hand.to, 2);
    until("its token in a step", || hand.step().rows.contains(&lane));
    assert_eq!(counted(), 1);
    drop((on, a));
}

/// The model says how many of its steps ended past their time: here each one.
#[test]
fn a_model_across_callers_counts_its_late_steps() {
    let rig = across(Rig::new(lasting(5)));
    assert_eq!(rig.model.late_steps(), 0);
    let text = prompt_of(1, 10);
    rig.model
        .generate_ids(
            sealed(0),
            &text.as_str().into(),
            &params(3, None),
            &mut NoSink,
        )
        .unwrap();
    let steps = rig.steps().len() as u64;
    assert!(steps >= 4, "{steps} steps");
    assert_eq!(
        (rig.model.late_steps(), rig.model.tokens_not_in_time()),
        (steps, 0)
    );
}

/// The times of the turns held on the host's clock: `make ci` runs them alone,
/// one at a time, as those of the module of the same name beside this one.
mod host_clock {
    use super::*;

    const fn ms(ms: u64) -> Duration {
        Duration::from_millis(ms)
    }

    /// SECURITY: a caller's words come at the same times whether its neighbour's
    /// tokens are picked on the device, there at once, late, or never, and
    /// though its own steps are short or long: 11 turns of 12 ms and 3 ms.
    #[test]
    fn a_caller_s_words_come_at_the_same_times_whatever_its_neighbour_does() {
        let turn = times(12_000, 0, 12_000, 0, 0);
        for neighbour in [
            Neighbour::OnDevice,
            Neighbour::AtOnce,
            Neighbour::After(6),
            Neighbour::Never,
        ] {
            for long in [0, 6] {
                // Two tries more, for a host that ran this thread late.
                let mut took = Vec::new();
                let on_time = (0..3).any(|_| {
                    let words = words_beside(neighbour, &hand_timed(lasting(long), turn).0);
                    took.push(words[11] - words[0]);
                    (words[11] - words[0]).abs_diff(ms(11 * 15)) < ms(3)
                });
                assert!(on_time, "{neighbour:?}, steps of {long} ms: {took:?}");
            }
        }
    }

    /// SECURITY: a prompt read in three steps gives its first word at the end
    /// of three turns, never before, whatever each step took, its last chunk
    /// one token or whole.
    #[test]
    fn the_steps_of_a_prompt_end_at_their_times_whatever_they_took() {
        // 100 ms, and 100 ms per 1,000 positions: chunks at 0, 64 and 128.
        let turn = times(100_000, 100_000, 1_000, 0, 0);
        let whole = Duration::from_micros(3 * 100_000 + 6_400 + 12_800) + 2 * BETWEEN_TURNS;
        for (long, len) in [(0, 129), (60, 192)] {
            let (hand, late) = hand_timed(lasting(long), turn);
            for _ in 0..3 {
                hand.gate.send(()).unwrap();
            }
            let asked = Instant::now();
            let a = hand.join_as(sealed(0), 1, len, 2, Mode::Device);
            let took = word_at(&a) - asked;
            assert!(took >= whole, "steps of {long} ms: {took:?}");
            assert!(took < whole + ms(20), "steps of {long} ms: {took:?}");
            assert_eq!(late.steps.load(Ordering::SeqCst), 0);
        }
    }

    /// SECURITY: a step that ends past its time is counted, and its results go
    /// out one whole turn later, whether it was 1 ms late or 20; the next turn
    /// goes from there.
    #[test]
    fn a_late_step_s_results_go_out_a_whole_turn_later_however_late_it_was() {
        for late_by in [1, 20] {
            let (hand, late) = hand_timed(lasting(60 + late_by), times(60_000, 0, 60_000, 0, 0));
            for _ in 0..2 {
                hand.gate.send(()).unwrap();
            }
            let asked = Instant::now();
            let a = hand.join_as(sealed(0), 1, 10, 3, Mode::Device);
            for (word, at) in [(1, ms(60 + 63)), (2, ms(2 * (60 + 63) + 3))] {
                let took = word_at(&a) - asked;
                assert!(took >= at, "word {word}, {late_by} ms late: {took:?}");
                assert!(
                    took < at + ms(15),
                    "word {word}, {late_by} ms late: {took:?}"
                );
                assert_eq!(late.steps.load(Ordering::SeqCst), word);
            }
        }
    }

    /// SECURITY: a turn in which no lane is ready lasts as the others do: the
    /// next step does not start when the first token comes.
    #[test]
    fn a_turn_with_no_lane_ready_lasts_as_the_others_do() {
        // The row, 3 ms, a turn of 30 ms with no step, 3 ms, the step.
        let whole = ms(3 + 30 + 3);
        for pick in [8, 25] {
            let fake = lasting(0);
            let (began, turn) = (fake.began.clone(), times(30_000, 0, 30_000, 0, 0));
            let (hand, late) = hand_timed(fake, turn);
            let a = hand.join_as(sealed(0), 1, 10, 9, Mode::Host);
            for round in 1..4 {
                hand.gate.send(()).unwrap();
                row_of(&a);
                let row = Instant::now();
                std::thread::sleep(ms(pick));
                picks(&hand.to, 1);
                until("the next step", || began.lock().unwrap().len() > round);
                let after = began.lock().unwrap()[round] - row;
                assert!(after.abs_diff(whole) < ms(5), "{pick} ms: {after:?}");
                assert_eq!(late.tokens.load(Ordering::SeqCst), round as u64);
            }
        }
    }

    /// SECURITY: a caller that leaves during a turn, one with a step or one
    /// with none, is not made to wait for it, does not end it, and its lane is
    /// given back in the next one.
    #[test]
    fn a_caller_that_leaves_during_a_turn_is_released_in_the_next_one() {
        for (mode, into) in [(Mode::Device, 0), (Mode::Host, 500)] {
            let (hand, _late) = hand_timed(lasting(0), times(400_000, 0, 400_000, 0, 0));
            let asked = Instant::now();
            let a = hand.join_as(sealed(0), 1, 10, 9, mode);
            let lane = hand.step().chunk.expect("a chunk").0;
            // Into the turn of the step, or the one after it, with no step.
            std::thread::sleep(ms(into));
            let left = Instant::now();
            hand.depart(1);
            assert!(
                left.elapsed() < ms(200),
                "its departure waited for the turn"
            );
            let next = hand.step();
            let turns = if into == 0 { 1 } else { 2 };
            assert!(
                asked.elapsed() >= turns * ms(403),
                "{mode:?}: the turn was cut"
            );
            assert_eq!(next.released, vec![lane], "{next:?}");
            assert!(next.rows.is_empty(), "{next:?}");
            drop(a);
        }
    }

    /// A step that fails is told at once, and the end of the batch waits for
    /// one turn at most.
    #[test]
    fn a_step_that_fails_is_told_with_no_wait_and_a_stop_waits_one_turn_at_most() {
        let long = times(2_000_000, 0, 2_000_000, 0, 0);
        let mut fake = Fake::new(4, 64, 512, 64);
        fake.fail_at = Some((0, "a value of a caller"));
        let (hand, late) = hand_timed(fake, long);
        let asked = Instant::now();
        let a = hand.join_as(sealed(0), 1, 10, 9, Mode::Device);
        hand.gate.send(()).unwrap();
        opened(&a);
        assert!(matches!(got(&a), Out::Stopped));
        assert!(asked.elapsed() < ms(1_000));
        assert_eq!(late.steps.load(Ordering::SeqCst), 0);

        // The senders gone during a turn: joined at its end.
        let (hand, _late) = hand_timed(lasting(0), times(300_000, 0, 300_000, 0, 0));
        let a = hand.join_as(sealed(0), 1, 10, 9, Mode::Host);
        hand.step();
        let asked = Instant::now();
        drop(hand);
        assert!(asked.elapsed() < ms(2 * 303), "{:?}", asked.elapsed());
        assert!(a
            .iter()
            .any(|o| matches!(o, Out::Stopped | Out::Released(_))));
    }

    /// Under every other scope no turn is timed: the next step goes as soon as
    /// it can, after a host pick as after a device one. The tokens are those of
    /// the scope across callers.
    #[test]
    fn no_other_scope_waits_for_a_turn() {
        let turns = 100 * (ms(1) + BETWEEN_TURNS);
        let answer = |rig: &Rig, seed| {
            let asked = Instant::now();
            let text = prompt_of(1, 10);
            let p = params(100, seed);
            let (_, ids) = rig
                .model
                .generate_ids(sealed(0), &text.as_str().into(), &p, &mut NoSink)
                .unwrap();
            assert_eq!(ids.len(), 100);
            (ids, asked.elapsed())
        };
        for seed in [None, Some(7)] {
            let (alone, took) = answer(&Rig::new(lasting(0)), seed);
            assert!(took < turns / 4, "seed {seed:?}: {took:?}");
            let rig = across(Rig::new(lasting(0)));
            let (ids, took) = answer(&rig, seed);
            assert_eq!(ids, alone);
            assert!(took + BETWEEN_TURNS >= turns, "seed {seed:?}: {took:?}");
        }
    }
}
