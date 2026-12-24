#!/usr/bin/env bash
# Pins the x0ne archive key in this tree, after the signing ceremony that made
# it offline: an Ed25519 primary and one Ed25519 signing subkey bound to it.
# Copies the PUBLIC keyring to
# x0ne-infer/archive-key/x0ne-archive-keyring.gpg, sets archive_key::RELEASE
# (include_bytes!), replaces the test that wanted no pin, and rewrites every
# text that says this tree pins no key: README.md, docs/README.md,
# docs/cloud.md, docs/attested-channel.md, docs/benchmarks.md,
# docs/sdk-e2e.md, docs/verification.md, x0ne-infer/THREAT_MODEL.md, the
# feature list (FEATURES.toml, FEATURES.md and the headnote of
# ci/features.py, kept as that script writes them), the LIMITS of
# x0ne-engine-cloud/src/up.rs and its golden. A text that names the
# transparency log too keeps saying that none is pinned:
# scripts/pin-transparency-log.sh rewrites it in its turn. Nothing is
# written unless every check passes and every text is found: a text that
# changed since is named, and the run stops there.
#
# Usage: scripts/pin-archive-key.sh <public/x0ne-archive-keyring.gpg> <primary fingerprint>
#   PIN_DATE=YYYY-MM-DD (default: today, UTC) dates the pin in the texts.
# Refuses: an armored or secret keyring, a primary that is not v4 Ed25519 or
# not the fingerprint given, a keyring that is not the ceremony's shape (one
# Ed25519 signing subkey, with one binding signature by the primary for
# signing, signed back by the subkey, alive through PIN_DATE, no revocation),
# a user ID containing TEST, a tree that already pins a key, and a user ID
# containing REHEARSAL (any case) unless ALLOW_REHEARSAL_KEY=1: a rehearsal
# pins its throwaway key in a throwaway clone only. Pin the export made at
# generation: a keyring exported after a change of expiry (a second binding),
# a rotation or a revocation is refused.
#
# Then, before anything is written, the Engine's check of a key to pin
# (x0ne-engine-tlog check-archive-key, archive_key::pinned_at), on a private
# copy of the bytes read, the ones written. That copy is made once every
# refusal above is passed: a keyring this script refuses, a secret one
# first, reaches no file. The check is stricter than the reader of a
# release relay (archive_key::pinned), which skips a certification of a
# user ID made by another key or that does not verify: here every signature
# packet of the keyring is verified and none is by another key, the
# back-signature embedded in the signing subkey's binding is verified too,
# and the key is valid at the end of PIN_DATE, its primary neither revoked
# nor expired (a direct-key signature included), a signing subkey live; any
# failure is a refusal. An embedded signature anywhere else than in the
# binding of a signing subkey is not read.
#
# Then: make ci, read the diff, commit. make ci holds the public texts to
# the claim register (x0ne-infer/tests/claim_register.txt): each unit that
# names a pin, or that a pin wrote, is listed for the state of the tree with
# why it is true, the values a pin writes as placeholders, so the ceremony's
# own values need no new entry. For a unit missing, this prints its stub:
#   cargo test -p x0ne-infer --test pin_transparency_log the_register_lists_every_unit_in_the_three_states
# Needs bash, perl (Cwd, Digest::SHA,
# File::Spec, File::Temp), git 2.32 or later, scripts/pin-tree.pl of this
# tree and x0ne-engine-tlog built from this tree's HEAD:
#   X0NE_GIT_SHA=$(git rev-parse HEAD) cargo build --release -p x0ne-infer --bin x0ne-engine-tlog
# target/release/x0ne-engine-tlog of the tree, or the build X0NE_ENGINE_TLOG
# names when the tree has none (a relative name is taken from the current
# directory); never one found on the PATH. The check must print its verdict
# for this fingerprint and PIN_DATE, name the keyring's subkey as the signing
# subkey it found live, and name the commit it was built from (X0NE_GIT_SHA,
# set by whoever builds it: the script compares that name, it does not
# rebuild). Refused: a build that names no commit or another one than this
# tree's HEAD, a directory that is not the top of a git tree, and a tree
# whose tracked files are not those of HEAD. That comparison is made by the
# script (scripts/pin-tree.pl), not by git status: the index must hold the
# entries of HEAD's tree and no other, and each file of that tree must be
# on disk with the same bytes, executable bit or link target, the bytes
# read and hashed by the script. Git only names HEAD, its tree and the
# index, with the GIT_* variables inherited dropped, the system's and the
# user's configuration unread and the index not rewritten; a repository
# that holds a replace ref is refused, a tree that belongs to another user
# too (safe.directory is not read), and a link in place of a directory of
# the tree; no filter, attribute or mark on an index entry takes part. The
# files written are reached through no symbolic link either, each through a
# new temporary beside it (<file>.pin-tmp, refused if it exists), and only
# in directories, from the top of the tree down, that belong to the user
# running this and that neither group nor others can write to (this script
# opens files by path: another account that could change a directory could
# move a write after its check). The directories above the tree, from /
# down, are of root or of this user and closed to group and others, or
# sticky with the next one of this user or of root; the run holds the top
# of the tree open and looks that its path still leads there before the
# comparison with HEAD, before the check of the paths to write, before
# each temporary and before each rename, and at no other step (held_root,
# scripts/pin-tree.pl). The directories of this user left open to group or
# others, above the tree and in it, are named in one refusal, with the
# command that closes them. One pin at a time on a tree, and none without
# the lock: a lock on pin.lock in its git directory, held to the end,
# refuses a second run; that directory is the tree's own .git, held to the
# same rule (a linked worktree or a separate git directory is refused: pin
# in a standalone clone), and a tree that cannot be locked is refused. The
# tree is taken by its physical path (pwd -P). A file this script reads is
# read once: the bytes compared with HEAD are the bytes rewritten, and one
# that belongs to another user, or that group or others can write to, is
# refused and named. The files are written in two phases, every temporary
# first, then a rename each: a failure before the first rename stops the
# run with the tree as it was, the temporaries and the directory it made
# removed and named, through the directory it holds when the path no longer
# leads there; one after it names the files replaced and the commands that
# restore them. A signal is held while the files are renamed. A file
# written is 0644 when new, whatever the umask, and has the mode of the
# file it replaces. Not compared: files git does not track or ignores. The
# repository's own configuration and objects are git's to read.
#
# A build refuses a REHEARSAL key (archive_key::pinned) as it refuses a
# TEST one: a tree pinned with ALLOW_REHEARSAL_KEY=1 passes this script's
# check and the test it writes, and trusts no image. A rehearsal stops
# there: make ci fails on that tree, by design, and the script says so.
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: $0 <public keyring .gpg> <primary fingerprint>" >&2; exit 2; }
# The tree by its physical path, with no link in it, and whole: a newline
# that ends it is kept (and refused below), not dropped by $( ).
ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd -P && echo .)
ROOT=${ROOT%??}
exec perl -w - "$ROOT" "$1" "$2" "${PIN_DATE:-$(date -u +%F)}" <<'PERL'
use strict;
use Digest::SHA qw(sha1_hex sha256 sha384 sha512);
use Fcntl qw(O_WRONLY O_CREAT O_EXCL);
use File::Temp qw(tempdir);
my ($root, $keyring, $fpr_in, $date) = @ARGV;
sub refuse { print STDERR "pin-archive-key: $_[0]; nothing written\n"; exit 1 }
# One pin at a time on this tree, from here to the last rename (pin_lock,
# scripts/pin-tree.pl), which is told the files this run writes: every
# directory to close on the way to one is named in one refusal.
require "$root/scripts/pin-tree.pl";
my $ring = 'x0ne-infer/archive-key/x0ne-archive-keyring.gpg';
my @writes = ($ring, qw(
    CHANGELOG.md FEATURES.md FEATURES.toml README.md ci/features.py
    docs/README.md docs/attested-channel.md docs/benchmarks.md docs/cloud.md
    docs/sdk-e2e.md docs/verification.md
    x0ne-engine-cloud/src/up.rs x0ne-engine-cloud/tests/golden/colors_forced.ansi
    x0ne-infer/THREAT_MODEL.md x0ne-infer/src/archive_key.rs
));
pin_lock($root, @writes);
# The files of this tree this run reads, each read once, here (read_once,
# scripts/pin-tree.pl): the comparison with HEAD below is made on these
# bytes, and so is every edit.
read_once($root, $_, 1) for grep { $_ ne $ring } @writes;
$date =~ /^\d{4}-\d{2}-\d{2}$/ or refuse("PIN_DATE $date: expected YYYY-MM-DD");
# Unix time of a UTC day's start (days_from_civil, H. Hinnant), and back.
sub day_start {
    my ($y, $m, $d) = split /-/, $_[0];
    $y -= 1 if $m <= 2;
    my $era = int($y / 400);
    my $yoe = $y - $era * 400;
    my $doy = int((153 * ($m > 2 ? $m - 3 : $m + 9) + 2) / 5) + $d - 1;
    return ($era * 146097 + $yoe * 365 + int($yoe / 4) - int($yoe / 100) + $doy - 719468) * 86400;
}
sub day_of { my @t = gmtime $_[0]; sprintf '%04d-%02d-%02d', $t[5] + 1900, $t[4] + 1, $t[3] }
day_of(day_start($date)) eq $date or refuse("PIN_DATE $date is not a date");
my $pin_end = day_start($date) + 86400;
(my $fpr = uc $fpr_in) =~ s/\s+//g;
$fpr =~ /^[0-9A-F]{40}$/ or refuse("fingerprint \"$fpr_in\": expected 40 hex digits (v4)");

open my $kh, '<:raw', $keyring or refuse("$keyring: $!");
my $k = do { local $/; <$kh> };
close $kh;
defined $k && length $k or refuse("$keyring is empty");
$k =~ /^\s*-----BEGIN/ and refuse("$keyring is ASCII-armored: give the binary public keyring");
length $k <= 65536 or refuse("$keyring: over 64 KiB");
# OpenPGP packets, old and new formats (RFC 9580 section 4.2).
my (@p, $i);
$i = 0;
while ($i < length $k) {
    my $ctb = ord substr $k, $i++, 1;
    $ctb & 0x80 or refuse("$keyring: no OpenPGP packet at byte " . ($i - 1));
    my ($tag, $len);
    my $byte = sub { $i < length $k or refuse("$keyring: truncated"); ord substr $k, $i++, 1 };
    if ($ctb & 0x40) {
        $tag = $ctb & 0x3f;
        my $o = $byte->();
        if    ($o < 192) { $len = $o }
        elsif ($o < 224) { $len = (($o - 192) << 8) + $byte->() + 192 }
        elsif ($o == 255) { $len = unpack 'N', substr($k, $i, 4); $i += 4 }
        else { refuse("$keyring: partial body length") }
    } else {
        $tag = ($ctb >> 2) & 0x0f;
        my $lt = $ctb & 3;
        if    ($lt == 0) { $len = $byte->() }
        elsif ($lt == 1) { $len = unpack 'n', substr($k, $i, 2); $i += 2 }
        elsif ($lt == 2) { $len = unpack 'N', substr($k, $i, 4); $i += 4 }
        else { refuse("$keyring: indeterminate packet length") }
    }
    defined $len && $i + $len <= length $k or refuse("$keyring: truncated packet");
    push @p, [$tag, substr($k, $i, $len)];
    $i += $len;
}
grep({ $_->[0] == 5 || $_->[0] == 7 } @p) and refuse("$keyring holds secret key material");
@p && $p[0][0] == 6 or refuse("$keyring does not start with a public key");
grep({ $_->[0] == 6 } @p) == 1 or refuse("$keyring holds more than one primary key");
my $pk = $p[0][1];
ord(substr $pk, 0, 1) == 4 or refuse("$keyring: the primary is not a v4 key");
my $got = uc sha1_hex("\x99" . pack('n', length $pk) . $pk);
$got eq $fpr or refuse("$keyring: its primary is $got, not $fpr");

# The ceremony's shape: one Ed25519 subkey, with one binding by the primary
# for signing (0x18), signed back by the subkey (0x19), alive through
# PIN_DATE, and no revocation. Perl has no Ed25519: here the packets, issuers,
# flags and dates, and the 16-bit digest prefix of each self-signature,
# binding and back-signature, which catches a signature copied from
# elsewhere, not a forged one. The signatures themselves, and the dates, are
# verified by the Engine's own check below (`archive_key::pinned_at`), before
# anything is written, and by the same check in the test this writes (make
# ci). A release build reads the keyring through `archive_key::pinned`.
sub ed25519_key {   # a v4 EdDSA key on Ed25519: (created, fingerprint)
    my ($what, $b) = @_;
    $b =~ /\A\x04(.{4})\x16\x09\x2b\x06\x01\x04\x01\xda\x47\x0f\x01\x01\x07\x40.{32}\z/s
        or refuse("$keyring: $what is not a version 4 Ed25519 key");
    return (unpack('N', $1), uc sha1_hex("\x99" . pack('n', length $b) . $b));
}
# The subpackets the Engine's reader understands (openpgp.rs, KNOWN); any
# other one marked critical voids its signature there.
my %KNOWN = map { $_ => 1 } 2, 3, 9, 11, 16, 21, 22, 23, 25, 27, 29, 30, 32, 33, 34, 39;
sub subpackets {   # [type, data] of each subpacket of an area
    my ($what, $a) = @_;
    my ($j, @s) = (0);
    my $short = sub { refuse("$keyring: $what: a truncated subpacket") };
    while ($j < length $a) {
        my $o = ord substr $a, $j++, 1;
        my $len = $o;
        if ($o >= 192 && $o < 255) {
            $j < length $a or $short->();
            $len = (($o - 192) << 8) + ord(substr $a, $j++, 1) + 192;
        } elsif ($o == 255) {
            $j + 4 <= length $a or $short->();
            $len = unpack 'N', substr($a, $j, 4);
            $j += 4;
        }
        $len >= 1 && $j + $len <= length $a or $short->();
        my $t = ord substr $a, $j, 1;
        ($t & 0x80) && !$KNOWN{$t & 0x7f} and refuse("$keyring: $what: unknown critical subpacket " . ($t & 0x7f));
        push @s, [$t & 0x7f, substr($a, $j + 1, $len - 1)];
        $j += $len;
    }
    return \@s;
}
my %HASH = (8 => \&sha256, 9 => \&sha384, 10 => \&sha512);
sub sig {   # a v4 EdDSA signature packet's fields
    my ($what, $b) = @_;
    length $b >= 6 or refuse("$keyring: $what is truncated");
    my ($v, $type, $pk, $h, $hl) = unpack 'C4 n', $b;
    $v == 4 && $pk == 22 or refuse("$keyring: $what is not a version 4 EdDSA signature");
    $HASH{$h} or refuse("$keyring: $what: hash algorithm $h, not SHA-256, SHA-384 or SHA-512");
    6 + $hl + 2 <= length $b or refuse("$keyring: $what is truncated");
    my $ul = unpack 'n', substr($b, 6 + $hl, 2);
    8 + $hl + $ul + 2 <= length $b or refuse("$keyring: $what is truncated");
    return {
        type     => $type,
        hash     => $HASH{$h},
        prefix   => substr($b, 0, 6 + $hl),
        left     => substr($b, 8 + $hl + $ul, 2),
        hashed   => subpackets($what, substr($b, 6, $hl)),
        unhashed => subpackets($what, substr($b, 8 + $hl, $ul)),
    };
}
sub hashed {   # the data of its hashed subpacket of this type, or undef
    my ($s, $t) = @_;
    my @v = map { $_->[1] } grep { $_->[0] == $t } @{$s->{hashed}};
    @v <= 1 or refuse("$keyring: a signature with two hashed subpackets of type $t");
    return $v[0];
}
sub time_of {   # a 4-byte time subpacket, required
    my ($what, $v) = @_;
    defined $v && length $v == 4 or refuse("$keyring: $what: no 4-byte time");
    return unpack 'N', $v;
}
sub issued_by {   # it names an issuer, and each issuer subpacket names this fingerprint
    my ($s, $f) = @_;
    my $raw = pack 'H*', $f;
    my @iss = grep { $_->[0] == 16 || $_->[0] == 33 } @{$s->{hashed}}, @{$s->{unhashed}};
    @iss or return 0;
    for (@iss) { $_->[1] eq ($_->[0] == 33 ? "\x04$raw" : substr($raw, 12)) or return 0 }
    return 1;
}
sub covers {   # its digest prefix is the one over these parts (RFC 9580 5.2.4)
    my ($s, @parts) = @_;
    my $data = join '', @parts, $s->{prefix}, "\x04\xff", pack('N', length $s->{prefix});
    return substr($s->{hash}->($data), 0, 2) eq $s->{left};
}
sub alive {   # a time plus an expiration period (absent or 0: none) lasts through PIN_DATE
    my ($what, $from, $period) = @_;
    defined $period or return;
    my $e = time_of("$what expiration", $period);
    $e == 0 || $from + $e >= $pin_end
        or refuse("$keyring: $what expires on " . day_of($from + $e) . ", before the end of PIN_DATE $date");
}
my ($pcreated) = ed25519_key('the primary', $pk);
my $pf = "\x99" . pack('n', length $pk) . $pk;
my @subi = grep { $p[$_][0] == 14 } 0 .. $#p;
@subi or refuse("$keyring has no subkey: the ceremony's key has one, its signing subkey, "
    . "and a keyring without it verifies nothing that subkey signs");
@subi == 1 or refuse("$keyring has " . @subi . " subkeys: the ceremony's key has one, its signing subkey");
my $si = $subi[0];
grep({ $_->[0] != 2 && $_->[0] != 13 } @p[1 .. $si - 1])
    and refuse("$keyring: a packet other than user IDs and signatures before the subkey");
grep({ $_->[0] != 2 } @p[$si + 1 .. $#p]) and refuse("$keyring: a packet other than a signature after the subkey");
my %sig = map { $_ => sig("signature packet " . ($_ + 1), $p[$_][1]) } grep { $p[$_][0] == 2 } 0 .. $#p;
for (sort { $a <=> $b } keys %sig) {
    my $t = $sig{$_}{type};
    $t == 0x20 || $t == 0x28 || $t == 0x30
        and refuse(sprintf "%s holds a revocation (signature type 0x%02x): the ceremony's key has none", $keyring, $t);
}
# The primary's newest self-signature on a user ID: its expiration.
my ($uid, $self);
for my $i (1 .. $si - 1) {
    if ($p[$i][0] == 13) { $uid = $p[$i][1]; next }
    my $s = $sig{$i};
    next unless defined $uid && $s->{type} >= 0x10 && $s->{type} <= 0x13 && issued_by($s, $fpr);
    covers($s, $pf, "\xb4" . pack('N', length $uid) . $uid)
        or refuse("$keyring: a self-signature does not cover the primary and its user ID (digest prefix)");
    my $c = time_of('a self-signature creation', hashed($s, 2));
    $self = [$c, hashed($s, 9)] if !$self || $c >= $self->[0];
}
$self or refuse("$keyring: no self-signature of the primary on a user ID");
alive('the primary', $pcreated, $self->[1]);
# The subkey, its one binding, and the back-signature in it.
my ($screated, $sfpr) = ed25519_key('the subkey', $p[$si][1]);
my $sf = "\x99" . pack('n', length $p[$si][1]) . $p[$si][1];
my @on = map { $sig{$_} } $si + 1 .. $#p;
@on or refuse("$keyring: the subkey is not bound to the primary (no binding signature)");
@on == 1 && $on[0]{type} == 0x18 or refuse("$keyring: the subkey carries " . @on . " signatures, not its one binding: "
    . "pin the export made at generation (a change of expiry adds a binding)");
my $bind = $on[0];
issued_by($bind, $fpr) or refuse("$keyring: the subkey's binding is not made by the primary");
covers($bind, $pf, $sf)
    or refuse("$keyring: the subkey's binding does not cover this primary and subkey (digest prefix)");
my $flags = hashed($bind, 27);
defined $flags && length $flags && (ord($flags) & 0x02)
    or refuse("$keyring: the subkey is not bound for signing (key flags)");
my $bcreated = time_of('the binding creation', hashed($bind, 2));
$bcreated >= $screated or refuse("$keyring: the subkey's binding predates the subkey");
alive('the signing subkey', $screated, hashed($bind, 9));
alive("the subkey's binding signature", $bcreated, hashed($bind, 3));
my @emb = map { $_->[1] } grep { $_->[0] == 32 } @{$bind->{hashed}}, @{$bind->{unhashed}};
@emb or refuse("$keyring: the signing subkey has no back-signature (primary key binding)");
@emb == 1 or refuse("$keyring: the signing subkey has " . @emb . " back-signatures");
my $back = sig('the back-signature', $emb[0]);
$back->{type} == 0x19
    or refuse(sprintf "%s: the back-signature is of type 0x%02x, not 0x19", $keyring, $back->{type});
issued_by($back, $sfpr) or refuse("$keyring: the back-signature is not made by the subkey");
covers($back, $pf, $sf)
    or refuse("$keyring: the back-signature does not cover this primary and subkey (digest prefix)");
my @uids = map { $_->[1] } grep { $_->[0] == 13 } @p;
@uids or refuse("$keyring has no user ID");
/TEST/ and refuse("$keyring: user ID \"$_\" says TEST") for @uids;
my $rehearsal = grep { /rehearsal/i } @uids;
$rehearsal and ($ENV{ALLOW_REHEARSAL_KEY} // '') ne '1'
    and refuse("$keyring: user ID \"" . (grep { /rehearsal/i } @uids)[0] . "\" says REHEARSAL: never the release pin; "
        . "ALLOW_REHEARSAL_KEY=1 pins it, in a throwaway clone");
# The files of this tree, as they were read once above; the edits are made
# in memory.
my %new;
sub file {
    my $rel = shift;
    return $new{$rel} //= read_once($root, $rel);
}
# A tree pins once. It is told so last, after every other refusal, so that
# each of them is what a tree that already pins a key gets too.
my $pinned = -e "$root/$ring" ? "$ring exists: this tree already pins a key"
    : file('x0ne-infer/src/archive_key.rs') =~ /^pub const RELEASE: Option<Pin> = None;$/m ? undef
    : 'x0ne-infer/src/archive_key.rs: RELEASE is not None, this tree already pins a key';
# The Engine's check of a key to pin, before anything is written
# (archive_key::pinned_at): every signature packet of the keyring verified
# and none by another key (Cert::parse_strict, stricter than the release
# relay's reader), and the key valid at the end of PIN_DATE as the release
# relay judges a signature made then. It is this tree's x0ne-engine-tlog
# (engine_tlog, scripts/pin-tree.pl). Its verdict must be the one line that
# names this fingerprint, PIN_DATE, the subkey read above as the signing
# subkey it found live, and the commit the binary was built from
# (X0NE_GIT_SHA at build time).
my $tlog = engine_tlog($root);
# One private copy of the bytes read, for that check to read (a directory
# of mode 0700, removed on exit), made only now: a keyring refused above,
# secret key material first, reaches no file. The keyring written is these
# same bytes, whatever the path given names by then.
my $private = tempdir('pin-archive-key.XXXXXXXX', TMPDIR => 1, CLEANUP => 1);
my $copy = "$private/keyring.gpg";
sysopen(my $ch, $copy, O_WRONLY | O_CREAT | O_EXCL, 0600) or refuse("$copy: $!");
binmode $ch;
(print $ch $k) && close($ch) or refuse("$copy: $!");
my ($verdict, $shown) = engine_check($tlog, $keyring, 'check-archive-key', $copy, $fpr, $date);
$verdict =~ /\Acheck-archive-key: \Q$fpr\E: every signature packet verified, none by another key; valid at the end of \Q$date\E \(UTC\); signing subkey ([0-9A-F]{40}); (?:built from git ([0-9a-f]{40})|built without a commit)\n\z/
    or refuse("$tlog check-archive-key: not the verdict of this tree's check for $fpr on $date: \"$shown\"");
my ($live, $built) = ($1, $2);
# The verdict is about this keyring: the subkey the check found live is the
# one read here, which a program echoing its arguments does not know.
$live eq $sfpr or refuse("$tlog check-archive-key: its verdict names signing subkey $live, "
    . "and the keyring's subkey is $sfpr");
# That commit must be the HEAD of this tree, a git tree whose tracked files
# are those of HEAD (tree_is_head, scripts/pin-tree.pl): a build that names
# no commit is refused.
tree_is_head($root, $tlog, $built, $pinned);
defined $pinned and refuse($pinned);
my $valid_at = $pin_end - 1;

# Edits, in memory; each anchor must be found exactly once.
sub swap {
    my ($rel, $old, $rep) = @_;
    my $s = file($rel);
    my $n = () = $s =~ /\Q$old\E/g;
    $n == 1 or refuse("$rel: the text to replace is there $n times, not once: \"" . substr($old, 0, 60) . "...\"");
    my $at = index $s, $old;
    substr($s, $at, length $old) = $rep;
    $new{$rel} = $s;
}
# A here-document ends in a newline; an anchor that ends mid-line drops it.
sub midline { my $s = shift; chomp $s; $s }
# The feature list: FEATURES.md is what ci/features.py writes from
# FEATURES.toml, a string of the one as it stands in the other. The same
# edit is made in both, and `ci/features.py --check` holds on the result.
sub listed { swap($_, @_) for 'FEATURES.toml', 'FEATURES.md' }

swap('x0ne-infer/src/archive_key.rs', <<'OLD', <<"NEW");
/// The release pin: None in a tree made before the signing ceremony.
pub const RELEASE: Option<Pin> = None;
OLD
/// The release pin of the signing ceremony, written on $date by
/// scripts/pin-archive-key.sh. A tree made before it had None.
pub const RELEASE: Option<Pin> = Some(Pin {
    primary_fingerprint: "$fpr",
    keyring: include_bytes!("../archive-key/x0ne-archive-keyring.gpg"),
});
NEW
swap('x0ne-infer/src/archive_key.rs', <<'OLD', <<"NEW");
    #[test]
    fn no_release_key_refuses_everything() {
        assert!(
            RELEASE.is_none(),
            "a pin landed: replace this test by one on its fingerprint"
        );
OLD
    /// The pin of $date passes the check it was pinned with
    /// (`pinned_at`); a release relay without one still refuses with NO_KEY.
    #[test]
    fn the_release_pin_is_the_ceremony_key() {
        let Some(pin) = &RELEASE else {
            panic!("RELEASE is None")
        };
        assert_eq!(
            pin.primary_fingerprint,
            "$fpr"
        );
        // Every signature packet of the keyring verified and none by
        // another key, and a signature made at the end of $date
        // verifies: the key was valid through the day it was pinned.
        let (cert, _) =
            pinned_at(pin, $valid_at).expect("the keyring passes the check it was pinned with");
        assert_eq!(
            cert.primary_fingerprint(),
            "$fpr"
        );
NEW
# A single-quoted here-document keeps backslashes as they are; a double-quoted one halves them.
swap('x0ne-engine-cloud/src/up.rs', <<'OLD', <<"NEW");
     pinned in its build, and a release relay that checks the reference's signature, \
     built before the signing ceremony without debug assertions and without \
     test-archive-key, pins none and refuses them all; whoever holds the \
     signing subkey can sign any image, and a revocation reaches you only with a new release;",
OLD
     pinned in its build, primary $fpr; \\
     whoever holds the signing subkey can sign any image, and a revocation reaches you \\
     only with a new release;",
NEW
swap('x0ne-engine-cloud/tests/golden/colors_forced.ansi',
    "pinned in its build, and a release relay that checks the reference's signature, built before the signing ceremony without debug assertions and without test-archive-key, pins none and refuses them all;",
    "pinned in its build, primary $fpr;");
swap('docs/cloud.md', <<'OLD', <<"NEW");
signing ceremony". **This source tree pins no archive key**: `RELEASE` is
`None`. A key revoked after a release keeps verifying in that release until
OLD
signing ceremony". **This source tree pins the archive key** with primary
`$fpr`, since $date
(keyring `x0ne-infer/archive-key/x0ne-archive-keyring.gpg`). A key revoked
after a release keeps verifying in that release until
NEW
swap('docs/cloud.md', <<'OLD', <<"NEW");
  archive key pinned in its build, and a release relay that checks the
  reference's signature, built before the signing ceremony without debug
  assertions and without `test-archive-key`, pins none and refuses them all;
  whoever holds the signing subkey can sign any image, and a revocation
  reaches you only with a new release;
OLD
  archive key pinned in its build, primary
  `$fpr`; whoever holds the signing subkey
  can sign any image, and a revocation reaches you only with a new release;
NEW
swap('x0ne-infer/THREAT_MODEL.md',
    'This source tree pins no archive key (`archive_key::RELEASE` is `None`).',
    "This source tree pins the archive key with primary `$fpr` since $date (`archive_key::RELEASE`, keyring `x0ne-infer/archive-key/x0ne-archive-keyring.gpg`).");
# Released entries are history: the pin is a new Unreleased entry.
swap('CHANGELOG.md', "## Unreleased\n\n", <<"NEW");
## Unreleased

- The x0ne archive key is pinned since $date, primary
  `$fpr` (`scripts/pin-archive-key.sh`,
  keyring `x0ne-infer/archive-key/x0ne-archive-keyring.gpg`). A release
  relay of this tree that checks the reference's signature, built before
  that without debug assertions and without `test-archive-key`, pins none
  and refuses every reference with 99.
NEW
swap('docs/attested-channel.md', <<'OLD', <<"NEW");
`reference::load`; 99, and a release relay of this tree that checks the
reference's signature, built before the signing ceremony without debug
assertions and without `test-archive-key`, pins no key and refuses every
reference, see
OLD
`reference::load`; 99; this tree pins the key with primary
`$fpr` since $date, and a release relay of this tree
that checks the reference's signature, built before then without debug
assertions and without `test-archive-key`, pins none and refuses every
reference, see
NEW
# The status lines keep the transparency log: it is pinned apart, later.
swap('docs/cloud.md', <<'OLD', <<"NEW");
> **Status: a session does not start from this source tree.** Its relay,
> built without debug assertions and without `test-archive-key`,
> pins no archive key, so it refuses every image reference and exits 99
> (measured on 2026-10-24), and it pins no transparency log, which a relay
> with the key refuses with 100. `up` asks the relay first and stops there,
OLD
> **Status: a session does not start from this source tree.** Its relay,
> built without debug assertions and without `test-archive-key`,
> pins the x0ne archive key, primary `$fpr`, since $date,
> but it pins no transparency log, so it refuses every image reference
> with 100. `up` asks the relay first and stops there,
NEW
swap('docs/attested-channel.md', <<'OLD', <<"NEW");
> **Status: does not start from this source tree.** The relay built here,
> without debug assertions and without `test-archive-key`,
> pins no archive key, so it refuses every image reference and exits 99
> (measured on 2026-10-24); with the key it would refuse them with 100, as
> it pins no transparency log. No `x0ne-cvm` image is published, and
OLD
> **Status: does not start from this source tree.** The relay built here,
> without debug assertions and without `test-archive-key`,
> pins the x0ne archive key, primary `$fpr`, since $date;
> it refuses every image reference with 100, as
> it pins no transparency log. No `x0ne-cvm` image is published, and
NEW
swap('README.md', <<'OLD', <<"NEW");
confidential**, and the cloud path does not start from this source tree: its
relay, built without debug assertions and without `test-archive-key`, pins no
archive key (exit 99) and no transparency log (exit 100), and no image is
published.
OLD
confidential**, and the cloud path does not start from this source tree: its
relay, built without debug assertions and without `test-archive-key`,
pins the x0ne archive key with primary `$fpr` since $date,
but no transparency log (exit 100), and no image is published.
NEW

# The texts that said no key is pinned without naming this tree's relay.
# Those that name the log too say it is not pinned yet:
# scripts/pin-transparency-log.sh finds them as written here.
# The refusal README shows, captured from a build that pins no key: with the
# key pinned the relay stops at the log, as captured on 2026-12-03 from a
# release build of a copy of these sources in which this script had pinned
# an archive key.
swap('README.md', <<'OLD', <<'NEW');
Built from this source tree, `cloud run` goes no further than its relay: the
relay has no archive key pinned yet and refuses every image reference, so
nothing is asked and nothing is created. Captured on 2026-12-03 from a release
build of this tree, in a container with no network and an empty home:

```console
$ x0ne cloud run qwen3:0.6b --project my-project
x0ne-engine cloud: the relay refused (99): image reference: this build pins no x0ne archive key: it was built before the signing ceremony, so it verifies no image reference; a build made after the ceremony pins the key, and no flag replaces it; no token was asked, nothing was created
$ echo $?
95
```
OLD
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
NEW
swap('README.md', <<'OLD', <<'NEW');
  admits no image reference yet: it pins no release key and no log
OLD
  admits no image reference yet: it pins the release key but no log
NEW
swap('README.md', <<'OLD', <<'NEW');
> path does not start from this source tree: no image is published and no
> release key is pinned. [What is left](#what-is-left) lists what is missing,
OLD
> path does not start from this source tree: no image is published and no
> transparency log is pinned. [What is left](#what-is-left) lists what is missing,
NEW
swap('README.md', <<'OLD', <<'NEW');
  predates the reference signature check: a relay that pins the release
  archive key waits for the signing ceremony.
OLD
  predates the reference signature check: no relay that pins the release
  archive key has run on real hardware.
NEW
swap('README.md', <<'OLD', <<'NEW');
path, the archive key's signing ceremony, a public transparency log and a
published image; signed distribution and an external audit.
OLD
path, a public transparency log and a
published image; signed distribution and an external audit.
NEW
swap('docs/README.md', <<'OLD', <<'NEW');
  from this source tree yet: no archive key is pinned, no image published.
OLD
  from this source tree yet: no transparency log is pinned, no image published.
NEW
swap('docs/attested-channel.md', <<'OLD', <<'NEW');
reference's signature under the TEST archive key. No relay that pins the
release archive key has run, on real hardware or anywhere.
OLD
reference's signature under the TEST archive key. No relay that pins the
release archive key has run on real hardware.
NEW
swap('docs/benchmarks.md', <<'OLD', <<'NEW');
- **A release build of this Engine on x0ne Core on the H100.** A relay that
  pins the release archive key waits for the signing ceremony
  ([hardware-runs.md](hardware-runs.md));
OLD
- **A release build of this Engine on x0ne Core on the H100.** No relay
  that pins the release archive key has run on real hardware
  ([hardware-runs.md](hardware-runs.md));
NEW
swap('docs/verification.md', <<'OLD', <<'NEW');
87); it stays TEST provenance until the signing ceremony, before which no
release archive key is pinned. The file of 0.2.0-beta.6 names no register.
OLD
87); it stays TEST provenance: no measurements file before 0.2.0-beta.10's has
release provenance. The file of 0.2.0-beta.6 names no register.
NEW
swap('docs/sdk-e2e.md', <<'OLD', <<'NEW');
   Until x0ne's archive key and log are pinned (the signing ceremony) and an
   image reference is published under them, a release build of the SDK
   without `test-anchor` admits no reference: the path runs only under the TEST keys.
OLD
   Until x0ne's log is pinned as its archive key is and an
   image reference is published under them, a release build of the SDK
   without `test-anchor` admits no reference: the path runs only under the TEST keys.
NEW
swap('docs/cloud.md',
    '(signed by the x0ne archive key; no release key is pinned yet)',
    "(signed by the x0ne archive key, pinned since $date)");
swap('docs/cloud.md', <<'OLD', <<'NEW');
([hardware-runs.md](hardware-runs.md)); until the
archive key and the log are pinned (the status at the top of this page), a
release build without `test-anchor` admits no image reference, here as in the relay;
OLD
([hardware-runs.md](hardware-runs.md)); until the
log is pinned as the archive key is (the status at the top of this page), a
release build without `test-anchor` admits no image reference, here as in the relay;
NEW
swap('x0ne-infer/THREAT_MODEL.md',
    'no published measurements file has release provenance, no release archive key is pinned, the release workflow',
    "no published measurements file before 0.2.0-beta.10's has release provenance, the release workflow");
swap('x0ne-infer/THREAT_MODEL.md',
    'can sign any image, and no release key or release measurements exist yet;',
    'can sign any image, and release measurements exist since 0.2.0-beta.10 only;');
# The headnote of the feature list, in the script that writes it and in
# what it wrote.
swap($_, 'no VM image is published, no release key is pinned and no external audit has been ',
    'no VM image is published, no transparency log is pinned and no external audit has been ')
    for 'ci/features.py', 'FEATURES.md';
listed('(10-18 and 10-22 predate the log check). No release key pinned, no published image.',
    '(10-18 and 10-22 predate the log check). No relay that pins the release archive key has run on real hardware, no published image.');
listed('up from an earlier build; a relay that pins the release archive key waits for the signing ceremony.',
    'up from an earlier build; no relay that pins the release archive key has run on real hardware.');
listed('This source tree pins no release archive key: its release relay refuses every reference (99); only the TEST key is pinned, in debug builds with test-archive-key and in SDK builds with test-anchor.',
    "This source tree pins the x0ne archive key since $date (docs/cloud.md, The image reference). It pins no transparency log, so its release relay still refuses every reference (100). Debug builds with test-archive-key and SDK builds with test-anchor pin the TEST key.");
listed('Provenance test-archive-key, release false, until the signing ceremony; cloud mode',
    "Provenance test-archive-key, release false: no measurements file before 0.2.0-beta.10's has release provenance; cloud mode");
listed('A release key, a signed distribution, a published image',
    'Signed binaries and a published image');
listed("Planned: the archive key's signing ceremony, then signed binaries and a published VM image you can pin.",
    "Planned: signed binaries and a published VM image you can pin. The archive key is pinned since $date.");
listed('CHANGELOG 0.2.0-beta.5 (RELEASE is None); docs/cloud.md, The image reference (the key, and scripts/pin-archive-key.sh, which pins it)',
    "CHANGELOG (the archive key pinned on $date); docs/cloud.md, The image reference (the key, and scripts/pin-archive-key.sh, which pinned it)");

# Write: the keyring and each file through a new temporary, then, when
# every temporary is written, a rename each (write_files): a failure before
# the first rename leaves the tree as it was. Each is under directories
# none of which is a symbolic link, in place of no link, each owned by this
# user and closed to group and others, and through no temporary left there
# (through_no_link; both in scripts/pin-tree.pl).
for my $rel (sort keys %new) {
    grep { $_ eq $rel } @writes or refuse("$rel is not among the files this script says it writes (\@writes)");
}
through_no_link($root, $_) for $ring, sort keys %new;
make_dir($root, 'x0ne-infer/archive-key') unless -d "$root/x0ne-infer/archive-key";
$new{$ring} = $k;
write_files($root, map { [$_, $new{$_}] } sort keys %new);
print "pinned: $_\n" for sort keys %new;
# A build refuses a REHEARSAL key (archive_key::pinned): the steps of make
# ci that run a release build against the pinned key fail on such a tree.
if ($rehearsal) {
    print "pin-archive-key: ALLOW_REHEARSAL_KEY=1: REHEARSAL key pinned, this tree is a rehearsal, never a release\n";
    print "pin-archive-key: primary $fpr, user ID @uids, $date. A rehearsal stops here, at the pin and "
        . "its own tests (the pin test of archive_key, the doc claims, the golden of the cloud client): "
        . "a build refuses a REHEARSAL key, so make ci fails on this tree, by design.\n";
} else {
    print "pin-archive-key: primary $fpr, user ID @uids, $date. Next: make ci, git diff, commit.\n";
}
PERL
