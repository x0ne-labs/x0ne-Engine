#!/usr/bin/env bash
# Pins the transparency log of image references in this tree, after the
# archive key (scripts/pin-archive-key.sh): sets transparency::RELEASE from a
# pin file, replaces the test that wanted no pin, and rewrites every text that
# says this tree pins no log: README.md, docs/README.md, docs/cloud.md,
# docs/attested-channel.md, docs/hardware-runs.md, docs/pinning.md,
# docs/sdk-e2e.md, x0ne-infer/THREAT_MODEL.md, the feature list
# (FEATURES.toml, FEATURES.md and the headnote of ci/features.py, kept as
# that script writes them); CHANGELOG.md gets a new Unreleased entry, its
# released entries are left as written. The texts that named the archive
# key too are found as scripts/pin-archive-key.sh left them. Nothing is
# written unless every check passes and every text is found: a text that
# changed since is named, and the run stops there.
#
# Usage: scripts/pin-transparency-log.sh <log.pin>
#   PIN_DATE=YYYY-MM-DD (default: today, UTC) dates the pin in the texts.
# The pin file, one value per line, '#' comments:
#   origin <the log's origin line>
#   log <the log's verifier key, Ed25519 (type 0x01), named by the origin>
#   witness <a witness's cosignature/v1 verifier key (type 0x04)>   (one or more)
#   quorum <how many distinct witnesses must cosign, 1 to their number, 31 at most>
#   max-age <seconds a cosignature counts, 1 to 31536000>
#   tiles <https:// location of the log's checkpoint and tiles>
# Refuses: a key ID that is not the key's, a log key named otherwise or of
# another type, a witness twice, two names for one key or a witness named
# as the log, a quorum or age out
# of range, a location that is not plain https or whose port is not 1 to
# 65535 (a first filter: the Engine's check below reads the location as the
# client does, and decides), an origin or witness that says
# TEST or names test.invalid, one that says REHEARSAL (any case) unless
# ALLOW_REHEARSAL_LOG=1 (a rehearsal, in a throwaway clone: a build refuses
# a REHEARSAL log, transparency::pinned, so that tree trusts no image and
# the rehearsal stops at the pin and its own tests), a tree whose
# archive key is not pinned yet, a tree that already pins a log.
# Prints the SHA-256 fingerprint of each key, as written on paper when it was
# made (x0ne-engine-tlog keygen).
#
# Then, before anything is written, the Engine's own reader of the shape of
# a pinned log (x0ne-engine-tlog check-log-pin, transparency::pinned_shape)
# on the pin file: the checks above are of the text, and that reader also
# refuses a key that is not a point of the curve. The test this script
# writes asserts the reader a build uses (transparency::pinned), or the
# shape alone for the pin of a rehearsal, which a build refuses. The check must print its verdict for the SHA-256
# of the bytes this script read, with the origin, the number of witnesses,
# the quorum and the age read here, and name the commit it was built from
# (X0NE_GIT_SHA, set by whoever builds it: the script compares that name, it
# does not rebuild). It is target/release/x0ne-engine-tlog of the tree, or
# the build X0NE_ENGINE_TLOG names when the tree has none; never one found
# on the PATH. Refused: a build that names no commit or another one than
# this tree's HEAD, a directory that is not the top of a git tree, and a
# tree whose tracked files are not those of HEAD, as scripts/pin-tree.pl
# compares them and says: commit the tree that pins the archive key, build
# x0ne-engine-tlog from that commit, then pin the log.
#   X0NE_GIT_SHA=$(git rev-parse HEAD) cargo build --release -p x0ne-infer --bin x0ne-engine-tlog
#
# Then: make ci, read the diff, commit. make ci holds the public texts to
# the claim register (x0ne-infer/tests/claim_register.txt): each unit that
# names a pin, or that a pin wrote, is listed for the state of the tree with
# why it is true, the values a pin writes as placeholders, so the ceremony's
# own values need no new entry. For a unit missing, this prints its stub:
#   cargo test -p x0ne-infer --test pin_transparency_log the_register_lists_every_unit_in_the_three_states
# Needs bash, perl (Cwd, Digest::SHA,
# File::Spec, MIME::Base64), git 2.32 or later, scripts/pin-tree.pl of this
# tree and that build.
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: $0 <log.pin>" >&2; exit 2; }
# The tree by its physical path, with no link in it, and whole: a newline
# that ends it is kept (and refused below), not dropped by $( ).
ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd -P && echo .)
ROOT=${ROOT%??}
exec perl -w - "$ROOT" "$1" "${PIN_DATE:-$(date -u +%F)}" <<'PERL'
use strict;
use Digest::SHA qw(sha256 sha256_hex);
use MIME::Base64 qw(decode_base64 encode_base64);
my ($root, $pinfile, $date) = @ARGV;
sub refuse { print STDERR "pin-transparency-log: $_[0]; nothing written\n"; exit 1 }
# One pin at a time on this tree, from here to the last rename (pin_lock,
# scripts/pin-tree.pl).
require "$root/scripts/pin-tree.pl";
my @writes = qw(
    CHANGELOG.md FEATURES.md FEATURES.toml README.md ci/features.py
    docs/README.md docs/attested-channel.md docs/cloud.md docs/hardware-runs.md
    docs/pinning.md docs/sdk-e2e.md
    x0ne-infer/THREAT_MODEL.md x0ne-infer/src/transparency.rs
);
pin_lock($root, @writes);
# The files of this tree this run reads, each read once, here (read_once,
# scripts/pin-tree.pl): the comparison with HEAD below is made on these
# bytes, and so is every edit.
read_once($root, $_, 1) for @writes, 'x0ne-infer/src/archive_key.rs';
$date =~ /^\d{4}-\d{2}-\d{2}$/ or refuse("PIN_DATE $date: expected YYYY-MM-DD");

open my $ph, '<:raw', $pinfile or refuse("$pinfile: $!");
my $pin = do { local $/; <$ph> };
close $ph;
defined $pin && length $pin or refuse("$pinfile is empty");
length $pin <= 16384 or refuse("$pinfile: over 16 KiB");
my (%one, @wit);
my $n = 0;
for my $l (split /\n/, $pin) {
    $n++;
    next if $l =~ /^\s*(#|$)/;
    my ($k, $v) = $l =~ /^(origin|log|witness|quorum|max-age|tiles) (\S+)$/
        or refuse("$pinfile line $n: unknown line \"$l\"");
    if ($k eq 'witness') { push @wit, $v; next }
    exists $one{$k} and refuse("$pinfile: $k twice");
    $one{$k} = $v;
}
exists $one{$_} or refuse("$pinfile: no $_ line") for qw(origin log quorum max-age tiles);
@wit or refuse("$pinfile: no witness line, at least one witness is required");

# A name as signed-note and a Rust string literal take it.
my $NAME = qr{^[A-Za-z0-9._~:/-]{1,255}$};
sub says_test {
    my ($what, $s) = @_;
    ($s =~ /TEST/ || $s =~ /test\.invalid/i)
        and refuse("$what \"$s\" says TEST: the TEST log's keys are derived from public strings");
}
my @rehearsal;
sub vkey {
    my ($what, $v) = @_;
    my ($name, $id, $b64) = $v =~ /^([^+\s]+)\+([^+]*)\+(.+)$/
        or refuse("$what \"$v\": not <name>+<key ID>+<key>");
    $name =~ $NAME or refuse("$what \"$name\": a name of letters, digits and ._~:/- only");
    says_test($what, $name);
    push @rehearsal, $name if $name =~ /rehearsal/i;
    $id =~ /^[0-9a-f]{8}$/ or refuse("$what $name: key ID \"$id\" is not 8 lowercase hex");
    $b64 =~ m{^[A-Za-z0-9+/]+=*$} or refuse("$what $name: the key is not base64");
    my $raw = decode_base64($b64);
    encode_base64($raw, '') eq $b64 or refuse("$what $name: the key is not canonical base64");
    length $raw == 33 or refuse("$what $name: " . length($raw) . " key bytes, expected 33");
    my $want = substr sha256_hex("$name\n$raw"), 0, 8;
    $want eq $id or refuse("$what $name: key ID $id is not the key's ($want)");
    return ($name, ord(substr $raw, 0, 1), substr($raw, 1));
}
sub fingerprint {
    my @h = unpack '(A4)*', uc substr(sha256_hex($_[0]), 0, 40);
    return "@h";
}

my $origin = $one{origin};
$origin =~ $NAME or refuse("origin \"$origin\": letters, digits and ._~:/- only");
says_test('origin', $origin);
push @rehearsal, $origin if $origin =~ /rehearsal/i;
my ($lname, $ltype, $lkey) = vkey('log key', $one{log});
$lname eq $origin
    or refuse("log key is named \"$lname\", the origin is \"$origin\": a log key is named by its origin");
$ltype == 0x01 or refuse(sprintf "log key %s: type 0x%02x, a log signs with Ed25519 (0x01)", $lname, $ltype);
my (%wname, %wkey);
$wkey{$lkey} = 'the log key';
for my $w (@wit) {
    my ($name, $type, $key) = vkey('witness', $w);
    $type == 0x04 or refuse(sprintf "witness %s: type 0x%02x, not a cosignature/v1 key (0x04)", $name, $type);
    # A signature under the origin's name is the log's (transparency::pinned_shape).
    $name eq $origin
        and refuse("witness $name carries the log's name: a witness is named by its own key, and a signature "
            . "under the log's name is the log's");
    $wname{$name}++ and refuse("witness $name twice");
    exists $wkey{$key} and refuse("witness $name: the same key as $wkey{$key}");
    $wkey{$key} = $name;
}
# A checkpoint carries at most this many signature lines, the log's among
# them (tlog::MAX_SIGNATURES, x0ne-infer/src/tlog.rs): a quorum of as many
# witnesses is never met.
my $MAX_SIGNATURES = 32;
my $q = $one{quorum};
($q =~ /^[1-9][0-9]{0,2}$/ && $q <= @wit) or refuse("quorum $q: between 1 and the " . @wit . " witnesses");
$q + 1 <= $MAX_SIGNATURES
    or refuse("quorum $q: at most " . ($MAX_SIGNATURES - 1) . ", as a checkpoint carries at most $MAX_SIGNATURES signatures, the log's among them");
my $age = $one{'max-age'};
($age =~ /^[1-9][0-9]{0,7}$/ && $age <= 31536000) or refuse("max-age $age: seconds, between 1 and 31536000 (a year)");
my $tiles = $one{tiles};
$tiles =~ m{^https://[A-Za-z0-9.-]+(?::([0-9]{1,5}))?(/[A-Za-z0-9._~/-]*)?$}
    or refuse("tiles $tiles: an https:// location, without credentials, query or fragment");
!defined $1 || ($1 >= 1 && $1 <= 65535) or refuse("tiles $tiles: the port is not a number from 1 to 65535");
my $allow = ($ENV{ALLOW_REHEARSAL_LOG} // '') eq '1';
@rehearsal and !$allow
    and refuse("\"$rehearsal[0]\" says REHEARSAL: never the release pin; ALLOW_REHEARSAL_LOG=1 pins it, in a throwaway clone");

# Edits, in memory; each anchor must be found exactly once.
my (%new, %old);
sub file {
    my $rel = shift;
    return $new{$rel} if exists $new{$rel};
    return $old{$rel} = $new{$rel} = read_once($root, $rel);
}
sub swap {
    my ($rel, $old, $rep) = @_;
    my $s = file($rel);
    my $c = () = $s =~ /\Q$old\E/g;
    $c == 1 or refuse("$rel: the text to replace is there $c times, not once: \"" . substr($old, 0, 60) . "...\"");
    my $at = index $s, $old;
    substr($s, $at, length $old) = $rep;
    $new{$rel} = $s;
}
# A pattern with the archive pin's fingerprint and date in $1 and $2.
sub rswap {
    my ($rel, $re, $rep) = @_;
    my $s = file($rel);
    # Count matches, not captures: a pattern with groups returns them all in list context.
    my $c = 0;
    $c++ while $s =~ /$re/g;
    $c == 1 or refuse("$rel: the text to replace is there $c times, not once: \"" . substr("$re", 0, 80) . "...\"");
    $s =~ s/$re/$rep->($1, $2)/e;
    $new{$rel} = $s;
}
# The feature list: FEATURES.md is what ci/features.py writes from
# FEATURES.toml, a string of the one as it stands in the other. The same
# edit is made in both, and `ci/features.py --check` holds on the result.
sub listed { swap($_, @_) for 'FEATURES.toml', 'FEATURES.md' }
file('x0ne-infer/src/archive_key.rs') =~ /^pub const RELEASE: Option<Pin> = None;$/m
    and refuse('x0ne-infer/src/archive_key.rs pins no archive key: pin the archive key first (scripts/pin-archive-key.sh)');
# A tree pins once. It is told so last, after every other refusal, so that
# each of them is what a tree that already pins a log gets too.
my $pinned = file('x0ne-infer/src/transparency.rs') =~ /^pub const RELEASE: Option<Pin> = None;$/m ? undef
    : 'x0ne-infer/src/transparency.rs: RELEASE is not None, this tree already pins a log';
# The Engine's reader of the shape of a pinned log, before anything is
# written (x0ne-engine-tlog check-log-pin, transparency::pinned_shape): it reads
# the pin file itself, and its verdict must be the one line that names the
# SHA-256 of the bytes read here, the origin, the number of witnesses, the
# quorum and the age read from them, and the commit the binary was built
# from (X0NE_GIT_SHA at build time). It is this tree's x0ne-engine-tlog,
# and that commit the HEAD of this tree, whose tracked files are those of
# HEAD (engine_tlog and tree_is_head, scripts/pin-tree.pl).
my $tlog = engine_tlog($root);
my $digest = sha256_hex($pin);
my ($verdict, $shown) = engine_check($tlog, $pinfile, 'check-log-pin', $pinfile);
my $nwit = @wit;
$verdict =~ /\Acheck-log-pin: SHA-256 \Q$digest\E: origin \Q$origin\E, the log key and \Q$nwit\E witness keys valid, quorum \Q$q\E, max-age \Q$age\E s; (?:built from git ([0-9a-f]{40})|built without a commit)\n\z/
    or refuse("$tlog check-log-pin: not the verdict of this tree's check for $pinfile (SHA-256 $digest): \"$shown\"");
tree_is_head($root, $tlog, $1, $pinned);
defined $pinned and refuse($pinned);

my $nw = @wit;
my $wlist = join ",\n", map { "`$_`" } @wit;
my $wrust = join '', map { "        \"$_\",\n" } @wit;
my $FPR = qr/`[0-9A-F]{40}`/;
# rustfmt (width 100): a field and its string share a line when they fit, else
# the string goes on the next line. Past 100 there too, rustfmt keeps the text.
sub rfield {
    my ($name, $value) = @_;
    my $line = "    $name: \"$value\",";
    return length($line) <= 100 ? "$line\n" : "    $name:\n        \"$value\",\n";
}
my ($rorigin, $rlog, $rtiles) = (rfield('origin', $origin), rfield('log_key', $one{log}), rfield('tiles', $tiles));
my $DAY = qr/\d{4}-\d{2}-\d{2}/;

swap('x0ne-infer/src/transparency.rs', <<'OLD', <<"NEW");
//! the archive key (`archive_key.rs`): `RELEASE` is None until x0ne runs a
//! log and witnesses agree to cosign it, and until then a release relay
//! refuses every reference; a debug build with `test-archive-key` pins the TEST log
OLD
//! the archive key (`archive_key.rs`): `RELEASE` names the log pinned on
//! $date (`scripts/pin-transparency-log.sh`); a release relay of this tree
//! that checks the reference's signature, built before that without debug
//! assertions and without `test-archive-key`, pins none and refuses every
//! reference; a debug build with `test-archive-key` pins the TEST log
NEW
swap('x0ne-infer/src/transparency.rs', <<'OLD', <<"NEW");
/// The release pin: None until x0ne runs a public log with witnesses.
pub const RELEASE: Option<Pin> = None;
OLD
/// The release pin of the transparency log, written on $date by
/// scripts/pin-transparency-log.sh. A tree made before it had None.
pub const RELEASE: Option<Pin> = Some(Pin {
$rorigin$rlog    witnesses: &[
$wrust    ],
    quorum: $q,
    max_age_s: $age,
$rtiles});
NEW
# The test written asserts the reader a build uses, `pinned`; the pin of a
# rehearsal, which that reader refuses, is held to its shape alone.
my $reader = $allow && @rehearsal ? 'pinned_shape' : 'pinned';
# rustfmt: a macro call whose arguments pass 60 columns goes one per line.
my $origin_eq = length("pin.origin, \"$origin\"") > 60
    ? "        assert_eq!(\n            pin.origin,\n            \"$origin\"\n        );\n"
    : "        assert_eq!(pin.origin, \"$origin\");\n";
swap('x0ne-infer/src/transparency.rs', <<'OLD', <<"NEW");
    /// The release pin: none yet, and a release relay refuses every reference saying why.
    /// A pin without a witness, with a log key of another name, or with
    /// a plain HTTP location is refused.
    #[test]
    fn no_release_log_refuses_everything_and_pins_are_checked() {
        assert!(
            RELEASE.is_none(),
            "a pin landed: replace this test by one on it"
        );
OLD
    /// The pin of $date passes `$reader` and is not the TEST log; a
    /// release relay without one refuses every reference saying why. A pin without
    /// a witness, with a log key of another name, or with a plain HTTP
    /// location is refused.
    #[test]
    fn the_release_pin_is_the_ceremony_log() {
        let Some(pin) = &RELEASE else {
            panic!("RELEASE is None")
        };
${origin_eq}        let release = $reader(pin).expect("the pin is the log written down");
        assert_ne!(release.log, log_key(), "the TEST log key");
        assert!(
            !release.witnesses.contains(&witness_key()),
            "the TEST witness key"
        );
NEW
rswap('README.md',
    qr/pins the x0ne archive key with primary ($FPR) since ($DAY),\nbut no transparency log \(exit 100\), and no image is published\.\n/,
    sub { "pins the x0ne archive key with primary $_[0] since $_[1]\n"
        . "and the transparency log `$origin` since $date, but no image is published.\n" });
rswap('docs/attested-channel.md',
    qr/> pins the x0ne archive key, primary ($FPR), since ($DAY);\n> it refuses every image reference with 100, as\n> it pins no transparency log\. No `x0ne-cvm` image is published, and\n/,
    sub { "> pins the x0ne archive key, primary $_[0], since $_[1],\n"
        . "> and the transparency log `$origin` since $date. No `x0ne-cvm` image is\n"
        . "> published, and\n" });
rswap('docs/cloud.md',
    qr/> pins the x0ne archive key, primary ($FPR), since ($DAY),\n> but it pins no transparency log, so it refuses every image reference\n> with 100\. `up` asks the relay first and stops there,\n> before the token\. No `x0ne-cvm` image is published to import:\n/,
    sub { "> pins the x0ne archive key, primary $_[0], since $_[1],\n"
        . "> and the transparency log `$origin` since $date. No `x0ne-cvm` image is\n"
        . "> published to import:\n" });
swap('docs/cloud.md', <<'OLD', <<"NEW");
does not sign its cosigner's name. **This source tree pins no log**:
`RELEASE` is `None`, and a release relay built from it refuses every
reference, with 99 while the archive key is not pinned and with 100 once it
is. x0ne runs no public log and no witness yet. A pinned log is read at its pinned `https://` location
OLD
does not sign its cosigner's name. **This source tree pins the log** `$origin`
since $date (`scripts/pin-transparency-log.sh <log.pin>`): log key
`$one{log}`; witnesses
$wlist;
quorum $q, maximum age $age s, tiles at `$tiles`. A release relay of this
tree that checks the reference's signature, built before that without debug
assertions and without `test-archive-key`, pins no log and refuses every
reference: with 99 if it was built before the archive key was pinned, with
100 after. A pinned log is read at its pinned `https://` location
NEW
swap('docs/pinning.md',
    '**Transparency log of image references (built, no log runs yet).**',
    "**Transparency log of image references (pinned since $date).**");
swap('docs/pinning.md', <<'OLD', <<"NEW");
alone visible to everyone; it does not make it good. This tree pins no log:
x0ne runs no public log and no witness yet, and a release relay refuses
every reference until one is pinned. It was tested against a local TEST log
OLD
alone visible to everyone; it does not make it good. This tree pins the
log `$origin` since $date ($nw witnesses, quorum $q); a release
relay of this tree that checks the reference's signature, built before that,
refuses every reference. It was tested against a local TEST log
NEW
swap('x0ne-infer/THREAT_MODEL.md',
    '**This source tree pins no log** (`transparency::RELEASE` is `None`): a release relay built from it refuses every reference, with 99 while the archive key is not pinned and with 100 once it is, and x0ne runs no log and no witness yet.',
    "**This source tree pins the log** `$origin` since $date (`transparency::RELEASE`, $nw witnesses, quorum $q): a release relay of this tree that checks the reference's signature, built before that, refuses every reference: with 99 if it was built before the archive key was pinned, with 100 after.");
swap('x0ne-infer/THREAT_MODEL.md',
    'done on a TEST log, 2026-10-22; no release log exists).',
    "done on a TEST log, 2026-10-22; the release log pinned on $date).");
# Released entries are history: the pin is a new Unreleased entry.
swap('CHANGELOG.md', "## Unreleased\n\n", <<"NEW");
## Unreleased

- The transparency log `$origin` is pinned since $date
  (`scripts/pin-transparency-log.sh`): $nw witnesses, quorum $q, maximum age
  $age s, tiles at `$tiles`. A release relay of this tree that checks the
  reference's signature, built before that without debug assertions and
  without `test-archive-key`, pins no log and refuses every reference: with
  99 if it was built before the archive key was pinned, with 100 after.
NEW

# The texts that said no log is pinned without naming this tree's relay,
# those that named the archive key too as scripts/pin-archive-key.sh left
# them. None says a pinned log was read: no run made that measurement.
swap('README.md', <<'OLD', <<'NEW');
reference was signed by the TEST key. With a relay built from this tree, `up`
stops before it asks for the cloud token and creates nothing (exit 95).
OLD
reference was signed by the TEST key. A relay built from this tree takes
only a reference signed by the key and shown in the log that it pins, and no
image is published.
NEW
# The refusal README shows, captured from a build that pins no log, goes:
# no run of a build that pins one has been captured.
swap('README.md', <<'OLD', '');
Built from this source tree, `cloud run` goes no further than its relay: the
relay pins no transparency log yet and refuses every image reference, so
nothing is asked and nothing is created. Captured on 2026-12-03 from a release
build of a copy of these sources in which `scripts/pin-archive-key.sh` had
pinned an archive key, in a container with no network and an empty home:

```console
$ x0ne cloud run qwen3:0.6b --project my-project
x0ne-engine cloud: the relay refused (100): image reference: not in the transparency log this build pins: this build pins no transparency log: no public log of x0ne image references exists yet, so it accepts no image reference; a build made once the log runs pins it, and no flag replaces it; no token was asked, nothing was created
$ echo $?
95
```

OLD
swap('README.md', <<'OLD', <<'NEW');
  without reading it. A release build of the SDK without `test-anchor`
  admits no image reference yet: it pins the release key but no log
OLD
  without reading it. A release build of the SDK without `test-anchor`
  admits an image reference only signed by the key and shown in the log it
  pins, and no image is published yet
NEW
swap('README.md', <<'OLD', <<'NEW');
> path does not start from this source tree: no image is published and no
> transparency log is pinned. [What is left](#what-is-left) lists what is missing,
OLD
> path does not start from this source tree: no image is published.
> [What is left](#what-is-left) lists what is missing,
NEW
swap('README.md', <<'OLD', <<'NEW');
  not in a browser tab, and a release build of the SDK without
  `test-anchor` admits no image reference yet. Since 2026-10-31 the SDK keeps the log's
OLD
  not in a browser tab, and no image is published for a release build of
  the SDK to admit. Since 2026-10-31 the SDK keeps the log's
NEW
swap('README.md', <<'OLD', <<'NEW');
path, a public transparency log and a
published image; signed distribution and an external audit.
OLD
path, a published image; signed distribution and an external audit.
NEW
swap('docs/README.md', <<'OLD', <<'NEW');
  from this source tree yet: no transparency log is pinned, no image published.
OLD
  from this source tree yet: no image published.
NEW
swap('docs/sdk-e2e.md', <<'OLD', <<'NEW');
   Until x0ne's log is pinned as its archive key is and an
   image reference is published under them, a release build of the SDK
   without `test-anchor` admits no reference: the path runs only under the TEST keys.
OLD
   Until an image reference is published under x0ne's archive key and log,
   both pinned, a release build of the SDK without `test-anchor` has none to
   admit: the path runs only under the TEST keys.
NEW
swap('docs/cloud.md', <<'OLD', <<'NEW');
([hardware-runs.md](hardware-runs.md)); until the
log is pinned as the archive key is (the status at the top of this page), a
release build without `test-anchor` admits no image reference, here as in the relay;
OLD
([hardware-runs.md](hardware-runs.md)); the
archive key and the log are pinned (the status at the top of this page) and
no image is published for a release build to admit, here as in the relay;
NEW
swap('docs/hardware-runs.md', <<'OLD', <<'NEW');
check against a log other than the TEST one (no public log or witness is
pinned).
OLD
check against a log other than the TEST one.
NEW
swap('x0ne-infer/THREAT_MODEL.md', <<'OLD', <<'NEW');
    and no public log exists).
OLD
    and no public log has been read).
NEW
# The headnote of the feature list, in the script that writes it and in
# what it wrote.
swap($_, 'no VM image is published, no transparency log is pinned and no external audit has been ',
    'no VM image is published and no external audit has been ')
    for 'ci/features.py', 'FEATURES.md';
listed('It pins no transparency log, so its release relay still refuses every reference (100). Debug builds with test-archive-key and SDK builds with test-anchor pin the TEST key.',
    "It pins the transparency log since $date (docs/cloud.md, The transparency log); no image is published. Debug builds with test-archive-key and SDK builds with test-anchor pin the TEST key.");
listed('tests/tlog_http.rs); docs/pinning.md (no public log)',
    'tests/tlog_http.rs); docs/pinning.md (no public log has been read)');
listed('README (What is left); docs/pinning.md (no public log)',
    'README (What is left); docs/pinning.md (no public log has been read)');
listed('TEST log only, no public log; the relay compares',
    'Tested on a TEST log only, no public log has been read; the relay compares');
listed('Only a TEST log exists today; the SDK already',
    'Tested on a TEST log only, no public log has been read; the SDK already');
listed('A public log of every image reference', 'A relay run by a third party');
listed('Planned: a public transparency log with witnesses, and a relay run by a third party.',
    "Planned: a relay run by a third party. The transparency log of image references is pinned since $date.");

# Write: each file through a new temporary, then, when every temporary is
# written, a rename each (write_files): a failure before the first rename
# leaves the tree as it was. Each is reached through no symbolic link, under directories of this user closed
# to group and others, and through no temporary left there
# (through_no_link; both in scripts/pin-tree.pl); a file read for a check
# only is left as it is, and not named.
my @write = grep { $new{$_} ne $old{$_} } sort keys %new;
for my $rel (@write) {
    grep { $_ eq $rel } @writes or refuse("$rel is not among the files this script says it writes (\@writes)");
}
through_no_link($root, $_) for @write;
write_files($root, map { [$_, $new{$_}] } @write);
print "pinned: $_\n" for @write;
print "pin-transparency-log: ALLOW_REHEARSAL_LOG=1: REHEARSAL log pinned, this tree is a rehearsal, never a release\n"
    if @rehearsal;
print "pin-transparency-log: origin $origin, $nw witnesses, quorum $q, max-age $age s, tiles $tiles, $date\n";
print "log key fingerprint ", fingerprint($one{log}), "\n";
print "witness $_ fingerprint ", fingerprint($_), "\n" for @wit;
# A build refuses a REHEARSAL log (transparency::pinned): a tree that pins
# one trusts no image, and the script does not send the rehearsal on to
# make ci.
print "Compare each fingerprint with the paper written when the key was made. ", @rehearsal
    ? "A rehearsal stops here, at the pin and its own tests (the pin test of transparency, the doc claims): "
        . "a build refuses a REHEARSAL log, so this tree trusts no image and make ci is not its check.\n"
    : "Next: make ci, git diff, commit.\n";
PERL
