//! The lines between the cloud CLI and the relay it starts: the relay's
//! control commands (`relay::parse_cmd`, written by the CLI) and the events
//! the CLI reads back (`proxy_link::parse_event`, written by the relay); and
//! the small texts next to them: a conversation handle, an HTTP date, an
//! expected measurement. Whoever runs the other end of the pipe writes them.
//!
//! The first byte picks the case:
//! - 0: a control line; 1: an event line;
//! - 2: a conversation handle (`context::Handle::parse`);
//! - 3: an IMF-fixdate (`remote_verify::parse_http_date`);
//! - 4: `register=hex` and `snp_measurement=hex`.
//!
//! Held, beyond "no panic": a `connect` command reads back the same from the
//! line it writes; a handle has one spelling.

#![no_main]

use libfuzzer_sys::fuzz_target;
use x0ne_engine_cloud::proxy_link;
use x0ne_infer::relay::{parse_cmd, Cmd};

fuzz_target!(|data: &[u8]| {
    let Some((&case, rest)) = data.split_first() else {
        return;
    };
    let Ok(m) = std::str::from_utf8(rest) else {
        return;
    };
    match case % 5 {
        0 => {
            if let Cmd::Connect {
                endpoint,
                boot_deadline_unix,
            } = parse_cmd(m)
            {
                let line = serde_json::json!({
                    "v": 1, "cmd": "connect", "endpoint": endpoint,
                    "boot_deadline_unix": boot_deadline_unix,
                })
                .to_string();
                assert_eq!(
                    parse_cmd(&line),
                    Cmd::Connect {
                        endpoint,
                        boot_deadline_unix
                    },
                    "a connect line does not read back the same"
                );
            }
        }
        1 => {
            if let Ok(e) = proxy_link::parse_event(m) {
                let _ = format!("{e:?}");
            }
        }
        2 => {
            if let Some(h) = x0ne_infer::context::Handle::parse(m) {
                assert_eq!(h.hex(), m, "two spellings of one conversation handle");
            }
        }
        3 => {
            let _ = x0ne_infer::remote_verify::parse_http_date(m);
        }
        _ => {
            let _ = x0ne_infer::verify::parse_expected_measurement(m);
            let _ = x0ne_infer::snp::parse_expected_snp_measurement(m);
        }
    }
});
