//! Callers who join and one who leaves while the turns go on: a turn's times
//! are the same whenever the tokens picked on the host come.

use super::*;

/// 10 ms, and what each position and each page adds is its own.
const TURN: TurnTime = times(10_000, 100_000, 10_000, 10_000, 700);
const STEPS: usize = 28;

/// The time of each turn of four callers: two join in the first, one in the
/// 7th, and one leaves in the 12th. Each token picked on the host comes 0 to
/// `most` ms after its row.
fn turns(most: u64) -> Vec<Duration> {
    let fake = Fake::new(4, 64, 512, 64);
    let began = fake.began.clone();
    let (hand, late) = hand_timed(fake, TURN);
    let on = hand.join_as(sealed(1), 1, 10, 60, Mode::Device);
    let host = |id: u64, len| {
        let from = hand.join_as(sealed(id as usize), id, len, 90, Mode::Host);
        let to = hand.to.clone();
        std::thread::spawn(move || {
            let mut drawn = id;
            for _ in from.iter().filter(|out| matches!(out, Out::Row(_))) {
                drawn = (drawn * 31 + 7) % 101;
                std::thread::sleep(Duration::from_millis(drawn * most / 100));
                picks(&to, id);
            }
        });
    };
    for step in 0..STEPS {
        // The thread is in this step: what is sent now is for the next turn.
        until("the step", || began.lock().unwrap().len() > step);
        match step {
            0 => {
                host(2, 70);
                host(3, 130);
            }
            6 => host(4, 200),
            11 => hand.depart(2),
            _ => {}
        }
        hand.gate.send(()).unwrap();
    }
    until("the turns", || late.turns.lock().unwrap().len() >= STEPS);
    let turns = late.turns.lock().unwrap()[..STEPS].to_vec();
    // Each caller leaves: `Hand` lets 64 steps through as it closes, fewer
    // than their answers have left.
    for id in [1, 3, 4] {
        hand.depart(id);
    }
    drop((on, hand));
    // Each from the time computed for the one before, or from whole turns
    // later where the host made a step late.
    for (k, pair) in turns.windows(2).enumerate() {
        let ((before, long), (at, time)) = (pair[0], pair[1]);
        let more = (at - before).checked_sub(BETWEEN_TURNS + time);
        let more = more.expect("a turn starts before the one before it is over");
        let whole = (long + BETWEEN_TURNS).as_nanos();
        assert_eq!(more.as_nanos() % whole, 0, "turn {}", k + 1);
    }
    turns.into_iter().map(|(_, time)| time).collect()
}

/// SECURITY: with callers who join and one who leaves, the time of every turn
/// is the same whether the tokens picked on the host come at once or late.
#[test]
fn the_turns_are_the_same_whenever_the_picks_come() {
    let at_once = turns(0);
    // A turn that reads a prompt is longer than the next by more than 5 ms,
    // and the turn that gives a lane's pages back by about 2 ms.
    let over = |ms: std::ops::Range<u64>| {
        let mut longer = at_once.windows(2).map(|w| w[0].saturating_sub(w[1]));
        longer.any(|d| ms.contains(&(d.as_millis() as u64)))
    };
    assert!(over(5..100) && over(1..4), "{at_once:?}");
    for most in [8, 40] {
        assert_eq!(turns(most), at_once, "picks up to {most} ms late");
    }
}
