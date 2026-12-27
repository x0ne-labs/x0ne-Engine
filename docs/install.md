# Installing a release

Two ways to install the client: a block that verifies the installer
against the release key, which the README's [Install](../README.md#install)
gives too, and a one-line command that does not. This page says what they
check, what the script does, how to remove it, the Debian package, and how
to verify a release by hand.

You need Linux on x86_64, and an x0ne API key to ask x0ne's hosted models.
With 0.2.0-beta.10, ask them through
[x0ne-proxy](../x0ne-proxy/README.md#verify-the-download), a program of its own.
From the version after it, `x0ne chat` serves a chat page that you open in your
browser, and `x0ne proxy` an API that OpenAI clients speak:
[Chat and API on this machine](#chat-and-api-on-this-machine).

Both need curl, and `ssh-keygen` from OpenSSH 8.1 or later (Debian, Ubuntu,
as root: `apt-get update && apt-get install curl openssh-client`; Fedora:
`dnf install openssh`). The slim Debian 13 and Ubuntu 24.04 images have
neither, and know no package until `apt-get update` has run; Fedora 43's has
no `ssh-keygen` (measured on 2026-11-19 and 2026-12-11).

Verify the installer against the release key, then run it:

```sh
(
  set -eu
  tag=v0.2.0-beta.10
  url=https://github.com/x0ne-labs/x0ne-Engine/releases/download/$tag
  dir=$(mktemp -d /tmp/x0ne.XXXXXXXXXX)
  cd "$dir"
  for f in SHA256SUMS SHA256SUMS.sig; do
    rc=$({ { s=0; curl -q --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL --max-filesize 65536 --max-time 120 "$url/$f" || s=$?; echo "$s" >&3; } | head -c 65536 > "$f"; } 3>&1)
    test "$rc" = 0 || { echo "the download of $f failed (exit status $rc)" >&2; exit 1; }
    test "$(wc -c < "$f")" -lt 65536 || { echo "the download of $f reached its size (65536 bytes)" >&2; exit 1; }
  done
  echo 'dev@x0ne.co namespaces="x0ne-engine-release" ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICYdHwVN3y1azWxmVmm7sMQOI/BJGN2YI7qpGiQ0+4/Y' > allowed_signers
  ssh-keygen -Y verify -f allowed_signers -I dev@x0ne.co -n x0ne-engine-release -s SHA256SUMS.sig < SHA256SUMS
  first=$(head -n 1 SHA256SUMS)
  test "$first" = "# x0ne-Engine $tag" || { echo "SHA256SUMS is not the list of $tag" >&2; exit 1; }
  line=$(awk '$2 == "install.sh"' SHA256SUMS)
  test -n "$line" || { echo "install.sh is not in SHA256SUMS" >&2; exit 1; }
  printf '%s\n' "$line" > install.sha256
  rc=$({ { s=0; curl -q --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL --max-filesize 1048576 --max-time 120 "$url/install.sh" || s=$?; echo "$s" >&3; } | head -c 1048576 > install.sh; } 3>&1)
  test "$rc" = 0 || { echo "the download of install.sh failed (exit status $rc)" >&2; exit 1; }
  test "$(wc -c < install.sh)" -lt 1048576 || { echo "the download of install.sh reached its size (1048576 bytes)" >&2; exit 1; }
  sha256sum -c install.sha256
  sh install.sh
)
```

The block stops at the first check that fails. In a new directory, which
`mktemp` makes from a name under `/tmp` (not `TMPDIR`), it downloads
`SHA256SUMS` and its signature, verifies the signature with `ssh-keygen -Y
verify` against the release key written in the block (the maintainer's,
`SHA256:+8onkVcMPL3D/8vOL/xn5TrHLGWNYOKWbWIMwM+BPtE`, the one `install.sh`
pins), checks that the list is the one of this release and names
`install.sh`, and only then downloads the script, checks its SHA-256
against the list, and runs it, by its name in that directory: nothing
downloaded runs before the release key has answered for it. Each download
is one transfer over https, redirects included, by a curl that reads no
configuration file (`-q`, its first argument: a `.curlrc` could turn the
certificate check off). Each has a time limit, 120 seconds (`--max-time`),
and a size: 64 KiB for the list and for its signature, 1 MiB for the script
(`--max-filesize`, which curl before 8.4.0 does not hold to on a size the
server does not announce: what curl receives goes through `head -c`, which
writes no more than that size, whatever curl's version). A pipe does not
pass curl's exit status on, and a signature or a checksum that verifies
says what the bytes are, not that curl ended well: a server that announces
a larger size, sends the file whole and closes leaves every byte, and a
curl that failed. So each download writes that status to a descriptor of
its own (3) once curl has ended, and reads it from there into `rc`, apart
from the bytes, which go to the file alone; the line after it stops the
block, with a message and a status that is not 0, unless `rc` is 0. The
status of `head`, which fails when it cannot write the file, is that of
the assignment, and stops the block as well (`set -e`). A file that
reaches its size is refused too, by the line after that one (`wc -c`): it
may have been cut there, and a signature file cut after a valid signature
would still verify, `ssh-keygen` reading no further than the signature.

Or in one line, without that check. This command trusts GitHub's HTTPS and
not the release key: the script it runs is whatever that address serves,
and whoever can replace the release's files there (GitHub, or an account
that publishes releases) has their script run as you. What the script then
downloads, it verifies against the key written in it, which says nothing of
the script itself. Use it where that trust is enough:

```sh
f=$(mktemp /tmp/x0ne-install.XXXXXXXXXX) && chmod 0600 "$f" && rc=$({ { curl -q --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL --max-filesize 1048576 --max-time 120 https://github.com/x0ne-labs/x0ne-Engine/releases/download/v0.2.0-beta.10/install.sh; echo "$?" >&3; } | head -c 1048576 > "$f"; } 3>&1) && [ "$rc" = 0 ] && [ "$(wc -c < "$f")" -lt 1048576 ] && l=$(head -n 1 "$f") && [ "$l" = '#!/bin/sh' ] && sh "$f"
```

The script comes from the release itself, under the tag: the file the
release workflow lists in `SHA256SUMS`, signed with the release key, and
attests, not the `main` branch. The one-line command saves it in a new file
of its own, which `mktemp` makes from a name under `/tmp` (not `TMPDIR`),
mode 0600: no other account can replace it there, `/tmp` being root's and
sticky. It never writes in the current directory, which may be shared or
hold a link of that name. Its curl reads no configuration file (`-q`), is
held to https and to 120 seconds, and what it receives goes through
`head -c`, which writes 1 MiB at most whatever curl's version (before
8.4.0, `--max-filesize` does not stop a transfer whose size the server
does not announce). A pipe does not pass curl's exit status on, and
nothing in the file can stand for it, the file being whatever the server
sent. So the command writes that status to a descriptor of its own (3)
once curl has ended, and reads it from there into `rc`: what curl
downloads goes to the file and nowhere else. The status of `head`, which
fails when it cannot write the file, is the pipeline's, and stops the
command. It then runs the file by that name only when `rc` is 0, when the
file is smaller than 1 MiB (one that reached that size may have been cut
there: a script of 1 MiB or more is refused) and when its first line is
`#!/bin/sh`, read by a `head` whose status stops the command too (an
assignment's). Otherwise it ends with a status that is not 0, and nothing
has run: when curl is missing, when the download fails or is cut short,
when it reaches the size, when the file cannot be written, or when what
came is empty or no script, where `curl ... | sh` would exit 0 with
nothing installed, or run half a script. The file it runs is the
release's `install.sh`, byte for byte: the command adds nothing to it.
`ci/tests/installer.sh` replays both commands, with the signed list
replaced, another key, another release, the script replaced, an answer
without end to each (with a curl that does not hold to `--max-filesize`
too), a script cut short, and an empty script; for the block, each of
its three downloads with a curl that ends in error once every byte has
come, and a `head` that fails or cannot write; and, for the one-line
command, a curl that fails after it wrote a whole script, a `head` that
fails or cannot write, and a script of the size or past it.

`make install-check` runs `install.sh` against fake releases served on
127.0.0.1, as an ordinary user without network, in Debian 13, Ubuntu 24.04,
Fedora 43 and Alpine 3 containers. What the script does, and nothing else:

- installs the release named on its `VERSION` line (0.2.0-beta.10);
  `--version <v>` or `X0NE_ENGINE_VERSION` picks another (the block
  above, ending `sh install.sh --version <v>`, or the one-line command,
  ending `sh "$f" --version <v>`), by the name of a release:
  `<number>.<number>.<number>`, each number of digits alone, then
  nothing, or `-` or `+` and what follows, of letters, digits, dots, `+`
  and `-`, which ends with a letter or a digit (`0.2.0-beta.8`); a `v`
  before it is accepted (`v0.2.0-beta.8`, the release's tag). Any other
  word (`latest`, `1.2-rc.3`) stops it before any request, and so does an
  empty one (`--version=`, or the variable set to nothing): the release
  of the `VERSION` line is installed only when no version is given;
- stops before any download on an OS other than Linux, a CPU other than
  x86_64, a `uname` that fails, or a system without the glibc loader
  (Alpine, musl);
- runs the programs of `/usr/sbin`, `/usr/bin`, `/sbin` and `/bin`
  only: its second line sets `PATH` to them before anything runs, and the
  `PATH` it is given is never read. A `curl` or any other program
  elsewhere (`/usr/local/bin`, `~/bin`) is not used. Of its environment it
  reads `HOME`, `X0NE_ENGINE_VERSION` and `X0NE_ENGINE_RELEASES_URL` (an
  https mirror) and nothing else: `HOME` alone says where it writes.
  `X0NE_ENGINE_INSTALL_DIR` and `X0NE_ENGINE_BINARIES_DIR`, which chose the
  directories before 0.2.0-beta.9, and `TMPDIR`, are not read. Its fourth
  line unsets `TMPDIR`, `CDPATH`, and `TAR_OPTIONS`, `GZIP` and
  `POSIXLY_CORRECT`, which would change what tar, gzip and the GNU tools
  do with what it checks; the programs it runs read their own variables
  otherwise (curl, its proxy and CA bundle variables, as anywhere). Every
  program whose output decides a check has its exit status checked, and
  none of them runs in a pipeline that would lose it. It expands no file
  name pattern (`set -f`): what a directory holds it asks `ls`, and an
  option of the shell about patterns (`failglob`, `nullglob`, `-f`)
  changes nothing;
- downloads `SHA256SUMS` and `SHA256SUMS.sig` from the release, then
  `x0ne-engine-x86_64-unknown-linux-gnu.tar.gz` and
  `x0ne-proxy-x86_64-unknown-linux-musl.tar.gz`, the archive of x0ne-proxy
  of that same release, with curl, over https
  only: an http mirror is refused before any request, a redirect to http
  by curl. It asks for these four files and no other. Each download is one transfer: curl
  reads no configuration file (`-q`: no `.curlrc`), every option it uses
  is given, it expands no pattern in the URL (`--globoff`) and makes no
  second attempt (`--retry 0`). Each download has a cap, checked before
  anything reads it: 64 KiB for `SHA256SUMS` and for its signature (775
  and 314 bytes in v0.2.0-beta.8), 128 MiB for each archive (9,606,440
  bytes for x0ne Engine's in v0.2.0-beta.8). curl refuses a larger size announced, and from
  curl 8.4.0 stops a transfer that reaches the cap. Whatever its version,
  curl writes to no file: what it receives passes through `head -c`, which
  writes one byte past the cap at most, then closes, so no download grows
  further on the disk, and that byte is what refuses it. Each download has
  a time limit as well: curl gives up on a connection not made within 60
  seconds, on a transfer that brings less than 1000 bytes a second for 60
  seconds, and in any case after 120 seconds for `SHA256SUMS` and for its
  signature, 3600 for each archive (the 9,606,440 bytes of v0.2.0-beta.8's
  take 23 minutes at 7000 bytes a second, a 56 kbit/s line); `timeout`
  stops curl 10 seconds later if it has not stopped by itself, and kills it
  10 seconds after that. A download that fails says how: its HTTP status,
  the cap, the stall or the time limit (one sentence for both), or the
  transfer cut short (curl's exit code);
- verifies `SHA256SUMS.sig` with `ssh-keygen -Y verify` (OpenSSH 8.1 or
  later) against the release key written in the script: the maintainer's
  SSH key, `SHA256:+8onkVcMPL3D/8vOL/xn5TrHLGWNYOKWbWIMwM+BPtE`, which
  signs the release tags too. It refuses if the signature is missing or
  does not verify, if `ssh-keygen` is missing or older than 8.1, or if the
  first line of `SHA256SUMS` names another release than the one asked for.
  No variable or option changes the key or skips the check; nothing is
  downloaded, extracted or run before it. That first line binds the list
  to its tag, not to a date. The release policy does the rest: a tag's
  `SHA256SUMS` is signed once and never signed again, and a fix is a new
  version under a new tag. Were two lists ever signed for one tag, a
  mirror could serve the older one and the script would take it: by that
  policy there is no such list, and the script does not guard against
  one;
- refuses to install if either archive is not listed in `SHA256SUMS`, or if
  its SHA-256 differs. x0ne-proxy comes with x0ne Engine, never one
  without the other: a list that does not name x0ne-proxy's archive is
  refused before either archive is asked for, and an archive it names that
  the release does not serve, once the four files were asked for. Both
  checksums are verified before either archive is listed or extracted;
- installs in two places only, under `HOME`: the binaries in
  `~/.local/lib/x0ne/v<version>/`, `x0ne-proxy` with them and, under
  `proxy/` there, the other files of its archive (its README, its
  security policy, its licenses, its release notes, its pins, an example
  of a pins file and `proxy-pins.py`, which writes the pins of another
  image as that README says); the commands `x0ne`, `x0ne-engine` and
  `x0ne-engine-proxy` in `~/.local/bin`, as links to them, and no command
  for x0ne-proxy. Before any
  request it has the system resolve `HOME` (`cd -P`, then `pwd -P`: every
  link on its path is followed by the system, none is read by the
  script), and names every directory by that path from then on. It does
  not judge those links: an account that can change one of them says
  where `HOME` is for every program of yours, this one included; what the
  script checks is the directory it gets. Every
  directory from `/` down to it must be root's or yours, and searchable,
  with no write permission for its group or for others in its mode,
  unless it is root's and sticky (as `/tmp`); `HOME` itself must be yours,
  with none. One that does not pass stops the install: the message names
  it and the `chmod` to run, its path quoted as a shell reads it back
  (a space or a quote in it changes nothing). Then `~/.local`, `~/.local/lib`,
  `~/.local/lib/x0ne` and `~/.local/bin`, in that order: each must be
  yours, and a directory (a link there is refused: the script uses those
  directories themselves). One of them that its group or others can write
  (`rwxrwxr-x`, as a umask of 002 makes it) is given `chmod go-w` by the
  script, which says so in one line and reads the mode again (the
  directory stays so when the install stops later); under an
  ACL the group bits are its mask, so the same `chmod` leaves none of its
  entries with `w`. The script counts no group's members and reads no
  ACL: a mode that shows such a `w` is refused at `HOME` and above it,
  removed in those four. What another account put in one of them while it
  could write there stays: the line names the mode the directory had.
  What `~/.local/lib/x0ne` holds is listed, once, by `ls`: a listing
  that fails (no read permission, a read error) stops the run there,
  before any request and before anything is removed, with `ls`'s own
  words. `~/.local/bin` may not be `~/.local/lib/x0ne` or a directory in it (by
  a mount; a link there is not followed): `find` gives each name there,
  whole, a line feed in it too, to the `sh` that compares the two
  (`-ef`), and a `find` that fails stops the run alike. `~/.local/bin`
  reaches that `sh` through its environment: `find` would put the name
  into an argument wherever it holds `{}`. It runs from `/`: GNU `find`
  fails where it cannot come back to the directory it was started in,
  and the script uses the directory it is started from for nothing. A name that cannot be
  examined is never taken for one that is not there: a directory, a
  command or a file is missing only on `ls`'s own "No such file or
  directory"; anything else `ls -ldn` says of it (a path too long, a read
  error) stops the run, an uninstall before it removes anything. No other
  account can then
  change what these paths name between a check and a use. What is
  missing under `HOME` is made with `mkdir -m 0755` (`rwxr-xr-x` whatever
  the umask or a default ACL; a set-group-ID bit the directory above
  passes on stays), and checked before anything is made in it; a
  directory the script made stays, as its `chmod go-w` does, when the
  run stops later;
- replaces a command of `~/.local/bin` only when it is a link this script
  makes: its text, read whole, is `../lib/x0ne/v<version>/<name>`, or
  `../lib/x0ne/bin/<name>` (v0.2.0-beta.8), whether that version is still
  there or not. An update asks nothing. Anything else at the name of one of
  the three commands (a program, another link, a broken one, a directory)
  is refused before anything is written, with `HOME` as it was and no
  request sent, and the message names it: see
  [Another x0ne in ~/.local/bin](#another-x0ne-in-localbin). The three names
  are read again under the lock, and once more after the downloads, before
  the version is put in place;
- lets one install or uninstall work at a time, under one lock, the
  directory `~/.local/.x0ne-install.lock` (`mkdir`, which fails when that
  name is there). An install and `--uninstall` take it alike, once `HOME`
  and `~/.local` passed their checks: whatever is changed in
  `~/.local/lib/x0ne` and `~/.local/bin` is so under the lock, by what was
  read under it. The lock comes after the
  checks of `HOME` and of `~/.local`: what the script did before it,
  making `~/.local` (an install) or giving it `chmod go-w`, stays when
  the run is then refused, by the lock or by anything after it. A run
  that finds the lock stops there, before any request and before it
  removes anything, and names it: two installs at once cannot leave the
  three commands on two versions, and of an install that ends beside it
  an uninstall removes all or nothing: never its commands alone, nor its
  release under commands that would lead nowhere. The script
  removes its lock when it ends: at its last line, on an error, or on a
  signal it can catch (a terminal that closes, an interrupt). A signal is
  not taken (it is ignored then, not kept for later) while the script
  makes, and notes as its own, the lock, its work directory or a link it
  has yet to rename, nor from the first command of its clean-up on: a
  step that hangs there (a network filesystem that stopped answering)
  can only be killed, and leaves what a killed run leaves. A
  lock it cannot remove is named, and the run
  fails: exit 1, or the status of the error that came first. A run that
  was killed (`kill -9`, a power cut) leaves the lock: once no other run
  is at work, `rmdir ~/.local/.x0ne-install.lock` (the refusal prints the
  command). It can leave its work directory too (below), and one name it
  was about to rename, `.x0ne-new.<process ID>` in a release's directory
  or `.x0ne-link.<process ID>` in `~/.local/bin`: no later run removes
  them, and `--uninstall` keeps a directory that holds one;
- works in a directory of its own, `.install.<the script's process ID>` in
  `~/.local/lib/x0ne`, made of mode 0700 by `mkdir` without `-p` (it fails
  if that name is there) under umask 077: the downloads, the verification
  and the extraction happen there. That directory must be yours and show
  no permission for its group or for others, as `ls` shows it (a
  set-group-ID bit it inherits gives none), and so must each file the
  script writes there (given mode 0600): a mount that keeps no mode is
  refused. The script uses that directory, and its clean-up knows it, only
  once it is seen private. At the end the clean-up removes the files the
  script wrote and extracted there, each by its name, then the directory
  with `rmdir`; it moves nothing, and removes nothing the run did not
  make. What it cannot remove does not stop it: it goes on to its lock,
  then names each thing left, and a run that had not failed fails (exit
  1; the status of an error before it is kept);
- lists the verified archive before it extracts it, each listing's exit
  status checked, and refuses it unless it holds
  `x0ne-engine-x86_64-unknown-linux-gnu/`, a directory, and, in it, the
  regular files the release workflow packs (`x0ne`, `x0ne-engine`,
  `x0ne-engine-cloud`, `x0ne-engine-proxy`, `LICENSE`, `LICENSING.md`,
  `NOTICE`, `THIRD_PARTY_LICENSES.html`), each once, and nothing else: no
  link, hard link or device, no directory under one of those names, no
  other name, none missing, none twice. The files it extracts are yours
  (`--no-same-owner`); it sets their modes, 0755 for the four binaries,
  0644 for the license files: no setuid bit, no write but yours, no binary
  without `x`. A release without `x0ne` (v0.2.0-beta.7 and those before
  it) is refused;
- lists x0ne-proxy's archive the same way, before either archive is
  extracted, and refuses it unless it holds
  `x0ne-proxy-x86_64-unknown-linux-musl/`, a directory, and, in it,
  `x0ne-proxy` and the nine regular files packed with it (`README.md`,
  `SECURITY.md`, `LICENSE`, `LICENSING.md`, `NOTICE`,
  `THIRD_PARTY_LICENSES.html`, its release notes, `pins.example.toml`,
  `proxy-pins.py`), each once, and, under `pins/`, directories and regular
  files alone, three names deep at most (`pins/<image>/pins.toml`,
  `pins/<image>/<model>/<file>`), each name a letter or a digit, then
  letters, digits, dots, underscores and hyphens: no link, hard link,
  device or pipe, no name twice, no `.` or `..`, no path from `/`, one
  `pins/<image>/pins.toml` at least, no directory without a file, 1024
  entries at most. A release whose archive of x0ne-proxy holds anything
  else, or lacks one of those files, is refused, with the previous install
  as it was. Its modes are set here too: 0755 for `x0ne-proxy`, 0644 for
  every other file, 0755 for the directories of the install;
- runs the new `x0ne --version` there, before it replaces anything, with
  the new `x0ne-proxy` given a second name beside it (a hard link in the
  work directory), and refuses unless it prints the version line of
  `x0ne-engine` and the line `x0ne-proxy <version>`, whole (an x0ne-proxy
  that says more of itself after its version is not a release's): a binary
  this machine cannot run (glibc too old) leaves the previous install as
  it was;
- makes `~/.local/lib/x0ne/v<version>` (`mkdir -m 0755`; one that is there
  is held as the four directories above), and writes the release's
  receipt, `.x0ne-receipt`: the SHA-256 and the name of each of the eight
  verified files, as a line of `SHA256SUMS` has them, of `x0ne-proxy` and
  of each other file of its archive alike (`proxy/<path>`), then the text of
  each of the three links it is about to make. The receipt is a file of
  the work directory, of mode 0600, and gets its name in the release's
  directory as the eight files do, before them: `--uninstall` removes
  nothing that a receipt does not list. Then it gives each of the eight
  files its name there in two steps, neither of which copies: a hard link
  to the verified file, made in that directory under the name
  `.x0ne-new.<process ID>` (`ln`), then the rename of that link onto the
  file's name, in that same directory (`mv`). `x0ne-proxy` follows them,
  then each other file of its archive, in the directory under `proxy/`
  that the archive gives it: `proxy` and each directory under it that is
  there is held as the four directories above before any file is put in
  place (a link or a file at one of those names is refused, with nothing
  put there), and each one missing is made (`mkdir -m 0755`) and held
  when the first file under `proxy/` is reached. A hard link does not cross
  a mount point: a release's directory that is one (another filesystem,
  or a directory of the same filesystem bound there) is refused at the
  first file, before anything is put in it, and so is a filesystem
  without hard links; the message gives `ln`'s own words. A file or a
  link of that name is replaced, nothing else in that directory is
  touched, and the same version installed before is never away: an
  install stopped half way leaves each of its files the previous one or
  the new one, whole (and the new receipt: the two list the same files
  for a tag signed once), and says which file it stopped at, with `ln`'s or
  `mv`'s own error: once that is resolved, run the script again (it
  does not tell to remove a file that works). An install removes nothing
  from a release's directory: a file under `proxy/` that an install of
  that same version put there and that this archive does not hold (pins
  under another name, which a tag signed once never has) stays, with no
  receipt that lists it any more;
- runs the `x0ne` now in that directory, from there, before any link
  moves, and stops unless it prints the version line again: an `x0ne`
  that does not run where it is installed leaves every command as it
  was, on the version it led to. The eight files, `x0ne-proxy` and what
  goes under `proxy/` are in the release's
  directory then, which the message says: a command that already led to
  that same version runs them;
- makes each command's link beside its name in
  `~/.local/bin` (`../lib/x0ne/v<version>/<name>`), checks that it leads
  to the program just installed, a regular file that can run (under a
  mount that follows no link, `nosymfollow`, it does not: refused at the
  first command, none changed), and renames it onto
  that name: each command switches from one version to the next at once,
  one command after the other (an install stopped between two of them
  leaves commands of two versions until it is run again).
  The link there before is replaced, never followed. A version installed
  before stays in its directory until `--uninstall`. No `sudo`; no shell
  file is edited: the script gives a line that adds `~/.local/bin` to `PATH`, for
  a shell startup file, only when no directory above `HOME` is root's,
  sticky and writable by others (as `/tmp`: `HOME` could be removed there
  and its name taken by another account), and when that path holds no
  character a `PATH` entry or a shell line reads otherwise (a colon, a
  quote, `$`, `\`).

What the script refuses: a `~/.local/bin` (or `~/.local`, `~/.local/lib`,
`~/.local/lib/x0ne`) that is a link, to a dotfiles directory, say, or
that is not yours; a directory above `HOME`, or `HOME` itself, that its
group or others can write (the message names the `chmod`), or that is
neither yours nor root's. The script installs in those places only:
elsewhere, as root, install the Debian package below, whose binaries go
to `/usr/bin`.

Read the script before it runs, if you wish: in the block, put
`echo "$dir/install.sh"` in place of the last line, `sh install.sh`,
read the file it names, then run it with `sh`; or run the one-line
command without its last `&& sh "$f"`, read the file `$f` names, then
run `sh "$f"`.

## Chat and API on this machine

`install.sh` puts x0ne-proxy next to `x0ne`. On your machine, it checks the
server's hardware proof, encrypts each question for that server and verifies
the receipt of each answer. By default, it uses the key of a server it has
verified for 300 seconds at most. Two commands start it. To chat in your browser:

```sh
x0ne chat
```

Once it says READY, open `http://127.0.0.1:8627/` in a browser on this
machine. The API is served too. To have the API alone:

```sh
x0ne proxy
```

On first use, `x0ne` asks for your x0ne API key on the terminal, does not show
it, and saves it with mode 600 in `$XDG_CONFIG_HOME/x0ne/key`, normally
`~/.config/x0ne/key`. Where there is no terminal, write the key in a file of
mode 600 yourself and give it with `--key-file <file>`.

Once it says READY, ask a first question from another terminal:

```sh
curl --noproxy '*' http://127.0.0.1:8627/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "qwen3:8b", "messages": [{"role": "user", "content": "Say hello."}]}'
```

The answer's `x0ne_proxy` field says what was verified. In your OpenAI client,
set `base_url` to `http://127.0.0.1:8627/v1`
([Python](../x0ne-proxy/README.md#use-it-from-the-openai-python-package)).

The release comes with the pins of one VM image, and any other image is
refused. If x0ne announced a new one, install the release that names it, or
[write its pins](../x0ne-proxy/README.md#the-pins) and give them with
`--pins <file>`. If x0ne announced nothing, stop there and
[tell us](../SECURITY.md#reporting).

Know its limits before your first question. The model reads your text inside
the confidential VM. The gateway receives your API key and sees the model's
name, the times, the sizes and the token counts. Any program on this machine
can use your quota. `--local-token-file` makes them send a token first; that
does not protect a machine that is already compromised.
[What it does not do](../x0ne-proxy/README.md#what-it-does-not-do) says the
rest. The Debian package does not carry x0ne-proxy.

## Another x0ne in ~/.local/bin

The command `x0ne` is x0ne Engine's. x0ne Harness 0.2.0 installs a command
of that name in the same directory; from 0.2.1 its command is `x0ne-code`.
Where an `x0ne` that no install of Engine's put there is in
`~/.local/bin`, the install stops with nothing written, and says:

```text
error: /home/you/.local/bin/x0ne is there and x0ne Engine did not install it. x0ne Harness 0.2.0 installs a command of that name; from 0.2.1 its command is x0ne-code. Nothing was installed. To replace it, run this script again with --replace-x0ne.
```

To replace it, run the block above ending `sh install.sh --replace-x0ne`,
or the one-line command ending `sh "$f" --replace-x0ne`: that file or link
is gone then, what a link led to stays as it was, and later updates need no
option. To keep it, move it to another name first. The option replaces no
directory, and no `x0ne-engine` or `x0ne-engine-proxy`: one of these that is
not this script's link stops the install the same way, for you to remove.
The copies that v0.2.0-beta.7 put under these two names are files, which
nothing there tells from another's program: remove them
[by hand](#removing-an-install-by-hand) once, then install.

## Uninstalling

To uninstall, the same script with `--uninstall` (the block above, ending
`sh install.sh --uninstall`, or the one-line command, ending
`sh "$f" --uninstall`) removes every version it installed, and takes no
version: with `--version`, or `--replace-x0ne`, it stops before it removes
anything.
`X0NE_ENGINE_VERSION`, which an install reads, is not read by `--uninstall`:
a shell that installed a version may keep it exported, and that changes
nothing. It goes by the receipts. Each directory of
`~/.local/lib/x0ne` with the name of a release (as for `--version`,
above; a directory: a link or a file under such a name is not followed,
and is kept and named) is first held as the four directories
are: yours, and given `chmod go-w`, which is said, when its group or
others can write it; one that is not yours stops the uninstall, nothing
removed. Its receipt, `.x0ne-receipt`, must be a regular file of yours
that no other account can write. A file of that directory is removed
only when its name and its SHA-256 are a line of the receipt: one of the
eight names, `x0ne-proxy`, or a file under `proxy/` that the receipt
lists (`proxy/<path>`, one to four names of a letter or a digit, then
letters, digits, dots, underscores and hyphens: a line that leads
anywhere else names nothing), below directories that are there and held
as the release's is (a link or a file under the name of one is not
followed: what the receipt lists under it is kept, which is said once); a command
of `~/.local/bin`, only when it is a link whose text, read whole, is
`../lib/x0ne/v<version>/<name>` and a line of that release's receipt,
and the program it leads to is not one that is kept: a command goes with
its program, never without it.
Then each directory under `proxy/` that holds nothing more goes
(`rmdir`, the deeper first; one that holds anything else is kept, which
is said, and keeps those above it), then the receipt and the release's
directory (`rmdir`), when that directory
holds nothing else; then `~/.local/lib/x0ne` if it is empty; and nothing
else. It never removes a directory with what it holds. A receipt of the
eight files alone, left by an install from before x0ne-proxy came with x0ne
Engine, is still taken.

What no receipt lists is kept, and named, which is no failure: a file
changed since the install (another SHA-256), a link or a directory under
one of the eight names, an `x0ne-proxy` or a file under `proxy/` that the
receipt does not list; a command that is there and is not this script's
link, each with its reason (a file or a directory of that name, a link
with another text, a link that names a release without a receipt that
lists it, a link whose program is kept); and a release's directory
without a receipt, or
with one that is not a regular file of yours that you alone can write:
nothing in such a directory is removed, nor a command that leads into it
(by hand, below). A directory that holds anything else (a file of yours,
a directory named otherwise, a name a killed install left, what a mount
point there holds under other names) is kept with its receipt, which the
script says: once you have removed what is yours there, `--uninstall`
removes the rest.

Everything is examined before anything is removed: the directories, the
receipts, each command's link, the SHA-256 of each file. What cannot be
examined or read (an `ls -ldn`, a `readlink`, a `cat` or a `sha256sum`
that fails otherwise than on a name that is not there) stops the
uninstall there, nothing removed, exit 1. Then the files go first, and a
command only after the program it leads to: where `rm` leaves a program
(a directory that does not let go of what it holds), its command stays
with it, and is named, so that no program is ever left without its
command. What it set out to remove and could not, it lists at the end,
and exits 1: a file of a release in a directory that does not let it go,
a command that `rm` leaves, a release's directory that is empty and stays
all the same (a mount point), or that cannot be listed. A release's
directory keeps its receipt as long as a file it lists, or a command that
leads into it, is still there: once what held them is resolved,
`--uninstall` again removes the rest. The releases' directories are those `ls` listed in
`~/.local/lib/x0ne` before anything was removed (a listing that fails
stops the uninstall there, nothing removed, exit 1). Exit status 0 says
that every file and every command a receipt lists, found as it lists it,
is removed, that no release's directory left with its receipt alone
stays, that what was kept is named, and that the clean-up removed its
lock. It checks the directories as the install
does (the mode of the four given `chmod go-w` alike), takes the same
lock at the same point, and uses no directory that was missing when it
checked: with no `~/.local` there is nothing to remove, and no lock is
taken. It keeps the model cache, the session logs
(`$XDG_STATE_HOME/x0ne-engine`, by default `~/.local/state/x0ne-engine`),
your x0ne API key (`$XDG_CONFIG_HOME/x0ne/key`, by default
`~/.config/x0ne/key`) and x0ne-proxy's memory of x0ne's log
(`$XDG_STATE_HOME/x0ne/log-memory`, by default
`~/.local/state/x0ne/log-memory`), by which x0ne-proxy notices a log that
went back: it opens neither the key nor that memory.

A release's directory kept for want of a receipt (one made by hand or by
another program: no released version of this script made one without)
is removed by hand, each name on its own check: in
`~/.local/lib/x0ne/v<version>`, `rm` the files that are the release's
(`ls -l` shows them), then `rmdir ~/.local/lib/x0ne/v<version>`; and
each command when `ls -l ~/.local/bin/<name>` shows
`-> ../lib/x0ne/v<version>/<name>`: `rm ~/.local/bin/<name>`.

An install made by 0.2.0-beta.8 left no receipt: its four binaries are in
`~/.local/lib/x0ne/bin`, its three commands links to them
(`../lib/x0ne/bin/<name>`). An install of a later version replaces those
commands and leaves that directory (a directory, not a link), which it
says. `--uninstall` removes that install by what stands for its receipt,
written in the script: the SHA-256 of the four binaries of v0.2.0-beta.8,
taken from the archive that release's signed `SHA256SUMS` lists, and the
text of its three links. The directory is held as a release's is. A
binary there is removed only when its SHA-256 is one of the four, a
command only when it is a link with that text and the binary it leads to
is not kept; then the directory, if it is empty. Anything else is kept and named: a binary that is not that
release's (another version installed by that script, a file changed
since), a file of yours there.

## Removing an install by hand

What `--uninstall` keeps of an install made by v0.2.0-beta.8, and the
copies v0.2.0-beta.7 left, are removed by hand, each name on its own check: one that shows
otherwise was replaced since, is not that install's, and stays.

- The binaries of v0.2.0-beta.8, only when `ls -ld ~/.local/lib/x0ne/bin`
  starts with `d` (a link there leads to files that are not this
  script's):
  `rm ~/.local/lib/x0ne/bin/x0ne ~/.local/lib/x0ne/bin/x0ne-engine ~/.local/lib/x0ne/bin/x0ne-engine-cloud ~/.local/lib/x0ne/bin/x0ne-engine-proxy`,
  then `rmdir ~/.local/lib/x0ne/bin`.
- Its three commands, one at a time, each on the word of its own link:
  when `ls -l ~/.local/bin/x0ne` shows `-> ../lib/x0ne/bin/x0ne`: `rm ~/.local/bin/x0ne`;
  when `ls -l ~/.local/bin/x0ne-engine` shows `-> ../lib/x0ne/bin/x0ne-engine`: `rm ~/.local/bin/x0ne-engine`;
  when `ls -l ~/.local/bin/x0ne-engine-proxy` shows `-> ../lib/x0ne/bin/x0ne-engine-proxy`: `rm ~/.local/bin/x0ne-engine-proxy`.
- The copies v0.2.0-beta.7 put in `~/.local/bin`, files, not links (`ls -l`
  of each starts with `-`; a link there is a later install's):
  `rm ~/.local/bin/x0ne-engine-cloud`, and, when no later install
  replaced them, `rm ~/.local/bin/x0ne-engine` and
  `rm ~/.local/bin/x0ne-engine-proxy`.
- The same names in the directories you gave that install
  (`X0NE_ENGINE_INSTALL_DIR`, `X0NE_ENGINE_BINARIES_DIR`), if any, on
  the same checks.

## Debian and Ubuntu package

The release also carries `x0ne-engine_amd64.deb`: the same binaries in
`/usr/bin`, byte for byte (the release workflow checks it), three in
v0.2.0-beta.7, and `x0ne` with them from v0.2.0-beta.8. It does not
carry x0ne-proxy, which `install.sh` alone puts beside `x0ne`: `x0ne
--version` there says `x0ne-proxy: not installed`. It installs
with `dpkg -i`, runs and removes in Debian 13 and Ubuntu 24.04 containers
(`ENGINE_DEB=<file> make install-check`). It needs `libc6`, `libstdc++6`,
`libgcc-s1` and `ca-certificates`.

The block below stops at the first command that fails: in a new
directory, which `mktemp` makes from a name under `/tmp` (not `TMPDIR`),
it downloads `SHA256SUMS` and its signature, verifies the signature as
`install.sh` does, checks that the list is the one of this release and
names the `.deb`, and only then downloads the `.deb`, checks its SHA-256,
and runs `dpkg` as root on it, by its name in that directory, never by a
path named again. Its downloads are held as those of the block at the top
of this page: https only, 64 KiB for the list and for its signature, 128
MiB in an hour at most for the package, and one whose curl or `head` ends
in error, or whose file reaches its size, stops the block, whatever bytes
had come (`rc`, `wc -c`). It needs curl and `ssh-keygen`
(`openssh-client`); `ci/tests/installer.sh` replays it. Already root, as in
a container, which often has no `sudo`: drop `sudo` from its last line.

```sh
(
  set -eu
  tag=v0.2.0-beta.10
  url=https://github.com/x0ne-labs/x0ne-Engine/releases/download/$tag
  dir=$(mktemp -d /tmp/x0ne.XXXXXXXXXX)
  cd "$dir"
  for f in SHA256SUMS SHA256SUMS.sig; do
    rc=$({ { s=0; curl -q --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL --max-filesize 65536 --max-time 120 "$url/$f" || s=$?; echo "$s" >&3; } | head -c 65536 > "$f"; } 3>&1)
    test "$rc" = 0 || { echo "the download of $f failed (exit status $rc)" >&2; exit 1; }
    test "$(wc -c < "$f")" -lt 65536 || { echo "the download of $f reached its size (65536 bytes)" >&2; exit 1; }
  done
  echo 'dev@x0ne.co namespaces="x0ne-engine-release" ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICYdHwVN3y1azWxmVmm7sMQOI/BJGN2YI7qpGiQ0+4/Y' > allowed_signers
  ssh-keygen -Y verify -f allowed_signers -I dev@x0ne.co -n x0ne-engine-release -s SHA256SUMS.sig < SHA256SUMS
  first=$(head -n 1 SHA256SUMS)
  test "$first" = "# x0ne-Engine $tag" || { echo "SHA256SUMS is not the list of $tag" >&2; exit 1; }
  line=$(awk '$2 == "x0ne-engine_amd64.deb"' SHA256SUMS)
  test -n "$line" || { echo "x0ne-engine_amd64.deb is not in SHA256SUMS" >&2; exit 1; }
  printf '%s\n' "$line" > asset.sha256
  rc=$({ { s=0; curl -q --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL --max-filesize 134217728 --max-time 3600 "$url/x0ne-engine_amd64.deb" || s=$?; echo "$s" >&3; } | head -c 134217728 > x0ne-engine_amd64.deb; } 3>&1)
  test "$rc" = 0 || { echo "the download of x0ne-engine_amd64.deb failed (exit status $rc)" >&2; exit 1; }
  test "$(wc -c < x0ne-engine_amd64.deb)" -lt 134217728 || { echo "the download of x0ne-engine_amd64.deb reached its size (134217728 bytes)" >&2; exit 1; }
  sha256sum -c asset.sha256
  sudo dpkg -i ./x0ne-engine_amd64.deb
)
```

## Verify a release by hand

The same steps, without installing: set `asset` to
`x0ne-engine_amd64.deb` or `install.sh` for the other files `SHA256SUMS`
lists. The asset is downloaded only once the signature and the list
verify, and held to 128 MiB and an hour.

```sh
(
  set -eu
  tag=v0.2.0-beta.10
  asset=x0ne-engine-x86_64-unknown-linux-gnu.tar.gz
  url=https://github.com/x0ne-labs/x0ne-Engine/releases/download/$tag
  dir=$(mktemp -d /tmp/x0ne.XXXXXXXXXX)
  cd "$dir"
  for f in SHA256SUMS SHA256SUMS.sig; do
    rc=$({ { s=0; curl -q --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL --max-filesize 65536 --max-time 120 "$url/$f" || s=$?; echo "$s" >&3; } | head -c 65536 > "$f"; } 3>&1)
    test "$rc" = 0 || { echo "the download of $f failed (exit status $rc)" >&2; exit 1; }
    test "$(wc -c < "$f")" -lt 65536 || { echo "the download of $f reached its size (65536 bytes)" >&2; exit 1; }
  done
  echo 'dev@x0ne.co namespaces="x0ne-engine-release" ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAICYdHwVN3y1azWxmVmm7sMQOI/BJGN2YI7qpGiQ0+4/Y' > allowed_signers
  ssh-keygen -Y verify -f allowed_signers -I dev@x0ne.co -n x0ne-engine-release -s SHA256SUMS.sig < SHA256SUMS
  first=$(head -n 1 SHA256SUMS)
  test "$first" = "# x0ne-Engine $tag" || { echo "SHA256SUMS is not the list of $tag" >&2; exit 1; }
  line=$(awk -v f="$asset" '$2 == f' SHA256SUMS)
  test -n "$line" || { echo "$asset is not in SHA256SUMS" >&2; exit 1; }
  printf '%s\n' "$line" > asset.sha256
  rc=$({ { s=0; curl -q --proto '=https' --proto-redir '=https' --tlsv1.2 -fsSL --max-filesize 134217728 --max-time 3600 "$url/$asset" || s=$?; echo "$s" >&3; } | head -c 134217728 > "$asset"; } 3>&1)
  test "$rc" = 0 || { echo "the download of $asset failed (exit status $rc)" >&2; exit 1; }
  test "$(wc -c < "$asset")" -lt 134217728 || { echo "the download of $asset reached its size (134217728 bytes)" >&2; exit 1; }
  sha256sum -c asset.sha256
  echo "verified: $dir/$asset"
)
```

With gh 2.102.0 or later, logged in (`gh auth login`), the build provenance
too, in that directory: the release workflow attests every file
`SHA256SUMS` lists.

```sh
gh attestation verify x0ne-engine-x86_64-unknown-linux-gnu.tar.gz --repo x0ne-labs/x0ne-Engine \
  --signer-workflow x0ne-labs/x0ne-Engine/.github/workflows/release.yml
```

Without a GitHub account, gh stops there (exit 4, "gh auth login"). Fetch
the attestation from GitHub's public API first, which needs no token, then
hand it to gh with `--bundle`. It needs curl and jq; the API answers 60
requests an hour to an address without a token.

```sh
d=$(sha256sum x0ne-engine-x86_64-unknown-linux-gnu.tar.gz | cut -d' ' -f1)
curl -q --proto '=https' --tlsv1.2 -fsSL --max-filesize 4194304 --max-time 120 "https://api.github.com/repos/x0ne-labs/x0ne-Engine/attestations/sha256:$d" \
  | jq -c '.attestations[].bundle' > bundle.jsonl
gh attestation verify x0ne-engine-x86_64-unknown-linux-gnu.tar.gz --bundle bundle.jsonl \
  --repo x0ne-labs/x0ne-Engine --signer-workflow x0ne-labs/x0ne-Engine/.github/workflows/release.yml
```

For v0.2.0-beta.7, with gh 2.104.0 and no GitHub login (2026-11-20), it
exits 0. On a terminal it prints `Verification succeeded!` and the build
workflow, `.github/workflows/release.yml@refs/tags/v0.2.0-beta.7`; piped,
it prints nothing, and the exit code is the verdict.

Other platforms build from source:
[docs/running.md](running.md#built-from-source).
