//! A row the engine cannot compute: its own caller is told so, and the
//! callers in the same steps keep their answers.

use super::*;

/// SECURITY: five requests of one caller, each of which fails at its third
/// row, beside two callers' answers. A failure is a neighbour's answer changed
/// or refused, a lane kept, or the batch stopped.
#[test]
fn a_failed_row_touches_its_own_caller_alone() {
    within(60, "a failed row", || {
        let mut fake = Fake::new(8, 64, 512, 64);
        // Token 63 (`t63`) in a prompt: no finite maximum at its third row.
        fake.nan_on = Some(63);
        fake.delay = Duration::from_millis(1);
        let rig = across(Rig::wide(fake));
        let ask = |k: usize, text: &str, max: usize| {
            let asked = params(max, None);
            rig.model
                .generate_turn_as(sealed(k), &text.into(), &asked, None, &mut NoSink)
        };
        let healthy = [1, 2].map(|k| prompt_of(k, 40).replace("t63", "t62"));
        let alone = [0, 1].map(|k| ask(k, &healthy[k], 150).unwrap().text.clone());
        let before = rig.entered.load(Ordering::SeqCst);
        std::thread::scope(|scope| {
            let (ask, healthy) = (&ask, &healthy);
            let beside = [0, 1].map(|k| scope.spawn(move || ask(k, &healthy[k], 150)));
            until("both answers begun", || {
                rig.entered.load(Ordering::SeqCst) >= before + 4
            });
            for _ in 0..5 {
                let e = ask(2, "t63 t1 t2", 12).expect_err("its row fails");
                assert_eq!(format!("{e:#}"), FAILED);
            }
            for (k, answer) in beside.into_iter().enumerate() {
                assert_eq!(answer.join().unwrap().unwrap().text, alone[k], "{k}");
            }
        });
        let widths = rig.model.inspect().unwrap().widths;
        // The two answers hold two lanes: a third is a request that fails.
        assert!(widths[3..].iter().sum::<u64>() > 0, "none beside both");
        assert!(!rig.model.out_of_service());
        rig.empty("after five failed requests");
    });
}
