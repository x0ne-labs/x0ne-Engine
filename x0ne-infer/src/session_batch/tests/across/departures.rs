//! Callers who leave, in the middle of their answers or in the line: the
//! callers who stay have their lanes and the answers they get alone.

use super::*;

/// SECURITY: 16 callers on 8 lanes, about half of them gone at a drawn
/// moment, so that lanes and pages pass from one caller to another. A failure
/// is a neighbour's token changed, or a lane or a page kept.
#[test]
fn departures_change_no_other_caller_s_answer() {
    let runs = 4 * deep() as u64;
    within(30 * runs, "departures", move || {
        let (mut left, mut stayed, mut shared) = (0, 0, 0);
        for seed in 0..runs {
            let mut rng = crate::prop_kit_tests::Rng::new(0x1854_0600 + seed);
            let drawn: Vec<(String, GenerationParams, Option<usize>)> = (0..16)
                .map(|i| {
                    let text = prompt_of(seed * 1000 + i, rng.between(1, 200));
                    let max = rng.between(2, 40);
                    let picks = rng.chance(1, 2).then(|| rng.below(1000) as u64);
                    let leaves = rng.chance(1, 2).then(|| rng.below(max));
                    (text, params(max, picks), leaves)
                })
                .collect();
            let alone = Rig::wide(Fake::new(1, 64, 512, 64)).model;
            let mut fake = Fake::new(8, 64, 512, 64);
            fake.delay = Duration::from_micros(300);
            let rig = across(Rig::wide(fake));
            left += drawn.iter().filter(|d| d.2.is_some()).count();
            stayed += drawn.iter().filter(|d| d.2.is_none()).count();
            std::thread::scope(|scope| {
                for (k, (text, asked, leaves)) in drawn.iter().enumerate() {
                    let (alone, beside, text) = (&alone, &rig.model, text.as_str());
                    scope.spawn(move || {
                        let Some(n) = leaves else {
                            let ids = |m: &SessionBatchModel| {
                                m.generate_ids(sealed(k), &text.into(), asked, &mut NoSink)
                                    .map(|(_, ids)| ids)
                                    .unwrap()
                            };
                            assert_eq!(ids(beside), ids(alone), "caller {k}");
                            return;
                        };
                        let mut sink = Leaves::after(*n);
                        let e = beside
                            .generate_turn_as(sealed(k), &text.into(), asked, None, &mut sink)
                            .expect_err("its caller left");
                        assert!(e.downcast_ref::<Cancelled>().is_some(), "{e:#}");
                    });
                }
            });
            shared += rig.model.inspect().unwrap().widths[2..].iter().sum::<u64>();
            rig.empty("after its callers");
        }
        assert!(left > 0 && stayed > 0, "{left} left, {stayed} stayed");
        assert!(shared > 0, "no step held two callers");
    });
}

/// SECURITY: four callers hold the lanes and four more wait. The first of the
/// line says it left, and the third has its release read. A failure is
/// another caller, of the line or in a lane, sent away with one of them.
#[test]
fn who_leaves_the_line_takes_no_other_with_it() {
    let hand = hand_across(Fake::new(4, 64, 512, 64));
    let join = |k: usize, words| hand.join_as(sealed(k), k as u64, 10, words, Mode::Device);
    // The first writes until the end of the test: there is always a step.
    let mut asked = vec![(join(0, 60), 60)];
    asked.extend((1..4).map(|k| (join(k, 8), 8)));
    hand.step();
    for (from, _) in &asked {
        opened(from);
    }
    asked.extend((4..8).map(|k| (join(k, 2), 2)));
    hand.publishing(4).join().unwrap();
    hand.depart(6);
    let mut said: Vec<Vec<Out>> = asked.iter().map(|_| Vec::new()).collect();
    let is_over = |outs: &Vec<Out>| outs.iter().any(|o| matches!(o, Out::Released(_)));
    while !said[1..].iter().all(is_over) {
        hand.step();
        for ((from, _), outs) in asked.iter().zip(&mut said) {
            outs.extend(from.try_iter());
        }
    }
    // The first still writes: it had words, and no end.
    assert!(!is_over(&said[0]) && said[0].len() > 1, "caller 0");
    for (k, outs) in said.iter().enumerate().skip(1) {
        let words = outs.iter().filter(|o| matches!(o, Out::Word(_))).count();
        let gone = [4, 6].contains(&k);
        assert_eq!(words, if gone { 0 } else { asked[k].1 }, "caller {k}");
        assert!(!gone || outs.len() == 1, "caller {k}");
    }
}
