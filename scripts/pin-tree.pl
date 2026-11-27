# Shared by scripts/pin-archive-key.sh and scripts/pin-transparency-log.sh,
# which load this file from their own tree and define refuse(): the
# x0ne-engine-tlog whose check clears what they pin, and the comparison of
# the tree with the commit that check says it was built from.
use strict;
use Cwd ();
use Digest::SHA ();
use Fcntl ();
use IO::Handle ();
use File::Spec ();
use POSIX ();

my $BUILD = 'X0NE_GIT_SHA=$(git rev-parse HEAD) cargo build --release -p x0ne-infer --bin x0ne-engine-tlog';

# The x0ne-engine-tlog of the tree at $root: the one built in it
# (target/release), or, when the tree has none (a CARGO_TARGET_DIR
# elsewhere), the build X0NE_ENGINE_TLOG names; never one found on the PATH:
# a name without a directory is a file of the current directory, and the
# program is run by its absolute path.
sub engine_tlog {
    my ($root) = @_;
    my $own = "$root/target/release/x0ne-engine-tlog";
    my $named = $ENV{X0NE_ENGINE_TLOG} // '';
    $named = File::Spec->rel2abs($named) if $named ne '';
    my $tlog = -e $own ? $own : $named;
    $tlog ne '' or refuse("no x0ne-engine-tlog built from this tree: build it here ($BUILD), "
        . "or name a build of this tree's HEAD in X0NE_ENGINE_TLOG");
    if (-e $own && $named ne '') {
        my @a = stat $own;
        my @b = stat $named;
        @b && $a[0] == $b[0] && $a[1] == $b[1]
            or refuse("X0NE_ENGINE_TLOG names $named, but this tree has its own build, $own: "
                . "unset X0NE_ENGINE_TLOG, or remove that build");
    }
    -f $tlog && -x _ or refuse("$tlog: not an executable file");
    return $tlog;
}

# The standard output of `$tlog @check` (a check sub-command and its
# arguments), whose reasons go to standard error; $what is refused if the
# check fails. The second value is that output made printable, for a
# refusal that quotes it.
sub engine_check {
    my ($tlog, $what, @check) = @_;
    open(my $vh, '-|', $tlog, @check) or refuse("$tlog: $!");
    my $verdict = do { local $/; <$vh> } // '';
    close $vh;
    $? == 0 or refuse("$what: refused by the Engine's check ($tlog $check[0], above)");
    (my $shown = substr $verdict, 0, 300) =~ s/[^\x20-\x7e]/?/g;
    return ($verdict, $shown);
}

# Git is asked about one tree and nothing else: every GIT_* variable
# inherited is dropped, and neither the system's nor the user's
# configuration is read.
sub git_alone {
    delete @ENV{grep { /^GIT_/ } keys %ENV};
    @ENV{qw(GIT_CONFIG_NOSYSTEM GIT_CONFIG_SYSTEM GIT_CONFIG_GLOBAL GIT_ATTR_NOSYSTEM GIT_NO_REPLACE_OBJECTS)}
        = (1, '/dev/null', '/dev/null', 1, 1);
}

# The tree a run pins is the directory it was given, to its end.
#
# held_root($root) refuses (or calls $fail) unless the path $root still
# leads, through directories no other account can change, to the directory
# this run holds open:
# - $root is absolute, holds no control character (a newline among them),
#   no "." or ".." name;
# - each directory above it, from / down, is a directory, not a link, of
#   root or of the user running this, and writable by neither group nor
#   others, unless it is sticky and the next directory on the way belongs
#   to that user or to root (/tmp): otherwise another account could put
#   another directory in the place of the next one;
# - $root itself is a directory, not a link, of the user running this,
#   writable by neither group nor others;
# - once pin_lock has opened it, $root is still that directory (device and
#   inode of the handle held), and the lock is held.
# The directories of that user left writable by group or others are not
# refused one by one: the whole way is walked, and one refusal names them
# all, with the command that closes them (open_dirs). With $open, a list,
# they are added to it and left to the caller to refuse.
# pin_lock makes this check first; tree_is_head, through_no_link and
# write_file (before its temporary and before its rename) make it again,
# and no other step does: not the run of the Engine's check, not the
# reading of the files to rewrite, not the making of a directory.
# Files are opened by their path: the rule on the directories is what keeps
# another account out, the look at the held directory is what sees a
# directory changed by the same user between two steps, not within one.
my ($LOCK, $HELD, $HELD_ID);
sub held_root {
    my ($root, $fail, $opening, $open) = @_;
    $fail //= \&refuse;
    (my $shown = $root) =~ s/[^\x20-\x7e]/?/g;
    $root =~ /[\x00-\x1f\x7f]/
        and $fail->("the path of the tree, $shown, holds a control character (a newline or another, shown "
            . "as ?): git's answers about it cannot be read line by line; pin a tree at a plain path");
    $root =~ m{\A/} or $fail->("$root is not an absolute path");
    my @names = grep { $_ ne '' } split m{/}, $root;
    grep({ $_ eq '.' || $_ eq '..' } @names) and $fail->("$root holds a . or .. name: give the tree by its real path");
    my @way = ('/');
    push @way, ($way[-1] eq '/' ? '' : $way[-1]) . "/$_" for @names;
    my @loose;
    for my $i (0 .. $#way) {
        my $at = $way[$i];
        my @st = lstat $at or $fail->("$at: $!");
        -l _ and $fail->("$at is a symbolic link: " . ($i == $#way
            ? 'a pin is written in the tree itself, give it by its real path'
            : "the tree $root is reached through it; give the tree by its real path"));
        -d _ or $fail->("$at is not a directory");
        if ($i == $#way) {
            $st[4] == $> or $fail->("$at is owned by uid $st[4], not by the user running this (uid $>): "
                . 'a pin is written only in a tree of that user (git calls it "dubious ownership", and '
                . "the user's safe.directory is not read here); run this as the owner of the tree");
            push @loose, [$at, $st[2]] if $st[2] & 022;
            !defined $HELD_ID || "$st[0]:$st[1]" eq $HELD_ID
                or $fail->("$at is no longer the directory this run holds: another directory has its name "
                    . 'since the run started');
            last;
        }
        $st[4] == 0 || $st[4] == $>
            or $fail->("$at is owned by uid $st[4], neither root nor the user running this (uid $>): its "
                . "owner can put another directory in the place of $way[$i + 1]; pin a tree under "
                . 'directories of your own');
        next unless $st[2] & 022;
        my @next = lstat $way[$i + 1];
        # The tree itself is held to its own rule, at the next turn.
        next if ($st[2] & 01000) && @next && ($i + 1 == $#way || $next[4] == 0 || $next[4] == $>);
        # A directory of this user is closed by one chmod, with the others.
        if ($st[4] == $> && !($st[2] & 01000)) {
            push @loose, [$at, $st[2]];
            next;
        }
        $fail->(sprintf '%s, a directory of uid %d, is writable by group or others (mode %04o)%s: they can put '
            . 'another directory in the place of %s; pin a tree under directories of your own',
            $at, $st[4], $st[2] & 07777, $st[2] & 01000 ? ', and what it holds on the way is not yours' : '',
            $way[$i + 1]);
    }
    if ($open) {
        push @$open, @loose;
    } elsif (@loose) {
        $fail->(open_dirs(@loose));
    }
    return if $opening;
    defined $LOCK && defined $HELD
        or $fail->('no pin lock is held: pin_lock comes before any check or write of a pin');
    my @held = stat $HELD;
    @held && "$held[0]:$held[1]" eq $HELD_ID
        or $fail->("$root: the directory this run holds cannot be read any more");
}

# The refusal that names every directory left writable by group or others
# (each a path and its mode), and the one command that closes them, each
# path quoted for the shell.
sub open_dirs {
    my @dirs = @_;
    my $quoted = join ' ', map { (my $q = $_->[0]) =~ s/'/'\\''/g; "'$q'" } @dirs;
    return (@dirs == 1 ? '1 directory is' : @dirs . ' directories are') . ' writable by group or others: '
        . join(', ', map { sprintf '%s (mode %04o)', $_->[0], $_->[1] & 07777 } @dirs)
        . ". A pin is written only where the user running this alone can change a name, from / down to "
        . "each file written. This one command closes them all:\n  chmod go-w -- $quoted\n"
        . "or pin in a clone made under umask 022 in a directory of your own "
        . "(docs/cloud.md, the tree of a pin)";
}

# The directories of the user running this, from $root down to the one
# that holds $rel, that group or others can write to, added to the list
# $open, each once ($seen). The others are safe_dirs's to refuse.
sub open_on_the_way {
    my ($root, $rel, $open, $seen) = @_;
    my @names = split m{/}, $rel;
    pop @names;
    my $at = $root;
    for my $name (@names) {
        $at .= "/$name";
        my @st = lstat $at or last;
        last unless -d _;
        push @$open, [$at, $st[2]] if $st[4] == $> && ($st[2] & 022) && !$seen->{$at}++;
    }
}

# What git says of the tree at $root for @ask (one rev-parse question): its
# whole answer less its final newline, or undef if git fails, the answer
# does not end with a newline, or holds another one.
sub git_says {
    my ($root, @ask) = @_;
    my $pid = open(my $gh, '-|') // refuse("fork: $!");
    if (!$pid) {
        open STDERR, '>', '/dev/null';
        exec('git', '-C', $root, 'rev-parse', @ask) or POSIX::_exit(127);
    }
    my $said = do { local $/; <$gh> } // '';
    close $gh;
    return undef unless $? == 0 && $said =~ s/\n\z// && $said !~ /\n/ && $said ne '';
    return $said;
}

# Refuses unless $root is the top of a git tree; $why ends the refusal.
# A tree git refuses for its ownership is said to be that.
sub top_of_git_tree {
    my ($root, $why) = @_;
    my $top = git_says($root, '--show-toplevel');
    if (!defined $top) {
        # Why git gave no top directory: what it says on standard error.
        my $pid = open(my $eh, '-|') // refuse("fork: $!");
        if (!$pid) {
            open STDERR, '>&', \*STDOUT;
            exec('git', '-C', $root, 'rev-parse', '--show-toplevel') or POSIX::_exit(127);
        }
        my $said = do { local $/; <$eh> } // '';
        close $eh;
        $said =~ /dubious ownership|safe\.directory|owned by someone else/
            and refuse("git refuses the repository of $root for its ownership (\"dubious ownership\"): the tree "
                . "belongs to another user, and the user's safe.directory is not read here; run this as the "
                . "owner of the tree");
    }
    defined $top && (Cwd::abs_path($top) // '') eq (Cwd::abs_path($root) // "\n")
        or refuse("$root is not a git tree" . (defined $top ? " (it is inside $top)" : '') . ": $why");
}

# One pin at a time on a tree, from the first check of a run to its last
# rename, and no pin without the lock: pin_lock holds $root open (held_root
# compares it later), then takes an exclusive lock (flock) on pin.lock in
# the git directory of the tree, held until the script exits. It refuses a
# run that finds the lock held, and any tree it cannot lock: a path git
# cannot be asked about line by line, a directory that is not the top of a
# git tree, a git directory that is not the tree's own .git. The file is
# left there, empty.
#
# The git directory is $root/.git and nothing else: a linked worktree or a
# separate git directory is refused, since the directories above a git
# directory elsewhere are not on the way to the tree and nothing would
# hold them to its rule. Inside the tree it is held to the rule of the
# directories written in (safe_dirs): a directory, not a link, of the user
# running this, writable by neither group nor others, or the run is
# refused before the lock file is opened; whoever can write there can take
# the lock file away, and a second run would then start.
#
# @rels are the files the run may write. Before git is asked anything, the
# directories of this user that group or others can write to are gathered:
# above the tree, the tree, its .git, and those down to each of @rels; one
# refusal names them all (open_dirs). A tree whose .git is not a directory
# is refused before that, for what it is.
sub pin_lock {
    my ($root, @rels) = @_;
    my (@open, %seen);
    held_root($root, undef, 1, \@open);
    my $own = "$root/.git";
    my @git = lstat $own;
    # Said first: closing the directories would not make such a tree pass.
    my $clone = 'a pin is made in a standalone clone, whose git directory is its own .git, a directory '
        . '(docs/cloud.md, the tree of a pin)';
    @git && -l _ and refuse("$own is a symbolic link: $clone");
    @git && !-d _
        and refuse("$own is a file, not a directory: if it names a git directory, the git directory of "
            . "$root is outside the tree (a linked worktree, or a separate git directory): $clone");
    push @open, [$own, $git[2]] if @git && -d _ && $git[4] == $> && ($git[2] & 022);
    open_on_the_way($root, $_, \@open, \%seen) for @rels;
    @open and refuse(open_dirs(@open));
    opendir($HELD, $root) or refuse("$root: $!");
    my @held = stat $HELD or refuse("$root: $!");
    $HELD_ID = "$held[0]:$held[1]";
    git_alone();
    top_of_git_tree($root, 'a pin is made at the top of one, and its lock is a file in its git directory');
    held_root($root, undef, 1);
    my $dir = git_says($root, '--absolute-git-dir')
        // refuse("git names no git directory for $root: the lock of a pin run is a file in it");
    $dir eq $own
        or refuse("the git directory of $root is $dir, outside the tree (the repository of another "
            . "directory names this one as its work tree, and $own is not it): $clone");
    my @st = lstat $dir;
    @st or refuse("$dir: $!");
    -l _ and refuse("$dir is a symbolic link: the lock of a pin run is a file in the git directory itself");
    -d _ or refuse("$dir is not a directory: the lock of a pin run is a file in the git directory");
    $st[4] == $> or refuse("$dir is owned by uid $st[4], not by the user running this (uid $>): "
        . "the lock of a pin run is a file in it");
    $st[2] & 022 and refuse(open_dirs([$dir, $st[2]]));
    my $lock = "$dir/pin.lock";
    sysopen($LOCK, $lock, Fcntl::O_RDWR | Fcntl::O_CREAT | Fcntl::O_NOFOLLOW, 0600) or refuse("$lock: $!");
    flock($LOCK, Fcntl::LOCK_EX | Fcntl::LOCK_NB)
        or refuse("another pin run holds $lock: one pin at a time on a tree, wait for it to end");
    held_root($root);
}

sub some {   # a count and the first five names, printable
    (my $list = join ', ', @_[0 .. ($#_ < 4 ? $#_ : 4)]) =~ s/[^\x20-\x7e]/?/g;
    return @_ . ": $list" . (@_ > 5 ? ', ...' : '');
}

# The files of the tree a pin script reads, each read once (read_once): its
# bytes, the mode and the owner of the open file, and why it was not read.
# tree_is_head compares those same bytes with HEAD, and the script rewrites
# those same bytes: no file is read again between its comparison and its
# rewriting. Once the tree is compared, no other file is read. A file that
# cannot be read is refused when its bytes are asked for, not when it is
# read ahead ($ahead).
my (%READ, $COMPARED);
sub read_once {
    my ($root, $rel, $ahead) = @_;
    if (!exists $READ{$rel}) {
        $COMPARED and refuse("$rel: asked for after the tree was compared with HEAD, which did not cover it");
        my ($bytes, @st, $why);
        if (open my $h, '<:raw', "$root/$rel") {
            @st = stat $h;
            local $/;
            $bytes = <$h>;
            $why = "$!" unless defined $bytes;
        } else {
            $why = "$!";
        }
        $READ{$rel} = [$bytes, @st ? ($st[2], $st[4]) : (0, $>), $why];
    }
    my ($bytes, undef, undef, $why) = @{$READ{$rel}};
    defined $bytes or $ahead or refuse("$rel: $why");
    return $bytes;
}

# Refuses unless $built, the commit the check $tlog says it was built from
# (undef: it names none), is the HEAD of the git tree at $root, and the
# tracked files of that tree are those of HEAD. $pinned, when defined, says
# the tree already pins: it is added to the refusal of a tree that differs.
#
# Git is asked four things, about this tree and nothing else: its top
# directory, its replace refs, the commit HEAD names, and the entries of
# that commit's tree and of the index. Every GIT_* variable inherited is
# dropped, neither the system's nor the user's configuration is read, and
# no optional lock is taken (the index is not rewritten). A repository that
# holds a replace ref is refused: git is told to leave them
# (--no-replace-objects), but before git 2.43 the repository's own
# core.useReplaceRefs turns them back on. The comparison is made here, not
# by git status: the index must hold the entries of HEAD's tree and no
# other, and each file that tree names must be on disk, under directories
# none of which is a symbolic link, a regular file with its bytes and its
# executable bit, or a symbolic link with its target, the bytes read here
# and hashed as git names a blob. No filter, attribute, end-of-line
# conversion, file-mode setting or mark on an index entry
# (assume-unchanged, skip-worktree) takes part. Not compared: files git
# does not track or ignores (the build directory, the file given to pin).
# The repository's own configuration and objects are git's to read: the
# commit is the one HEAD names there. A tree that belongs to another user
# is one git refuses, since the user's safe.directory is not read.
#
# A file the script has read (read_once) is compared by the bytes read
# then, not read again, and every file it reads must be one of HEAD's
# tree, owned by the user running this and writable by neither group nor
# others: one refusal names them all, with the command that closes them.
sub tree_is_head {
    my ($root, $tlog, $built, $pinned) = @_;
    held_root($root);
    defined $built or refuse("$tlog names no commit (built without X0NE_GIT_SHA), so it may be a build of "
        . "any source: build it from this tree's HEAD ($BUILD)");
    git_alone();
    # `git <arguments>` in this tree: its standard output, or undef if it fails.
    my $git = sub {
        open(my $gh, '-|', 'git', '--no-optional-locks', '--no-replace-objects', '-C', $root, @_)
            or refuse("git: $!");
        my $out = do { local $/; <$gh> } // '';
        close $gh;
        return $? == 0 ? $out : undef;
    };
    # GIT_CONFIG_GLOBAL and GIT_CONFIG_SYSTEM are read since git 2.32: an
    # older git would read the user's configuration all the same.
    my ($major, $minor) = ($git->('version') // '') =~ /\Agit version (\d+)\.(\d+)/
        or refuse('git: no version read');
    $major > 2 || ($major == 2 && $minor >= 32)
        or refuse("git $major.$minor: 2.32 or later is needed, to leave the user's configuration unread");
    # This directory is the top of a git tree, not a copy of the files inside
    # another one, whose HEAD git would answer with.
    top_of_git_tree($root, "there is no HEAD to compare the commit of $tlog ($built) with");
    # No replace ref: with one, git may read another object where one is
    # named, the commit of HEAD or its tree included.
    my $replace = $git->('for-each-ref', '--format=%(refname)', 'refs/replace/');
    defined $replace or refuse("git for-each-ref failed in $root");
    my @replace = split /\n/, $replace;
    @replace and refuse("the repository of $root holds replace refs (" . some(@replace) . "): git may read "
        . "another object where one is named, the commit of HEAD included; delete them "
        . "(git replace -d <object>) and pin again");
    my $head = $git->('rev-parse', '--verify', '-q', 'HEAD') // '';
    chomp $head;
    $head eq $built
        or refuse("$tlog was built from git $built, and this tree's HEAD is " . ($head eq '' ? 'none' : $head)
            . ": build it from this tree's HEAD ($BUILD)");
    # HEAD's tree: <mode> <type> <object>\t<path>, and the index:
    # <mode> <object> <stage>\t<path>.
    my $tree = $git->('ls-tree', '-r', '-z', '--full-tree', $head);
    defined $tree or refuse("git ls-tree failed in $root");
    my (%want, %staged, %differs);
    for (split /\0/, $tree) {
        my ($mode, $id, $path) = /\A([0-7]{6}) [a-z]+ ([0-9a-f]{40}|[0-9a-f]{64})\t(.+)\z/s
            or refuse("git ls-tree in $root: an entry that is not <mode> <type> <object> <path>");
        $want{$path} = [$mode, $id];
    }
    my $index = $git->('ls-files', '-s', '-z');
    defined $index or refuse("git ls-files failed in $root");
    for (split /\0/, $index) {
        my ($mode, $id, $stage, $path) = /\A([0-7]{6}) ([0-9a-f]+) ([0-3])\t(.+)\z/s
            or refuse("git ls-files in $root: an entry that is not <mode> <object> <stage> <path>");
        $staged{$path} = 1;
        my $w = $want{$path};
        $stage == 0 && $w && $w->[0] eq $mode && $w->[1] eq $id or $differs{$path} = 1;
    }
    # A directory of the tree is a directory on disk, not a link to one.
    my %real;
    my $under_real_dirs = sub {
        my @names = split m{/}, $_[0];
        pop @names;
        my $dir = $root;
        for (@names) {
            $dir .= "/$_";
            $real{$dir} //= (lstat $dir) && -d _ ? 1 : 0;
            return 0 unless $real{$dir};
        }
        return 1;
    };
    for my $path (keys %want) {
        my ($mode, $id) = @{$want{$path}};
        my $file = "$root/$path";
        my @st = $under_real_dirs->($path) ? lstat $file : ();
        my $bytes;
        if (!$staged{$path} || !@st) {
        } elsif ($mode eq '120000') {
            $bytes = readlink $file if -l _;
        } elsif (($mode eq '100644' || $mode eq '100755') && -f _ && !($st[2] & 0100) == ($mode eq '100644')) {
            if (exists $READ{$path}) {
                $bytes = $READ{$path}[0];
            } elsif (open my $fh, '<:raw', $file) {
                local $/;
                $bytes = <$fh>;
            }
        }
        # Anything else (a submodule, a directory or a device in the file's
        # place, a link in place of a directory above it, a file that
        # cannot be read) differs.
        my $blob = defined $bytes ? 'blob ' . length($bytes) . "\0" . $bytes : undef;
        defined $blob && (length $id == 40 ? Digest::SHA::sha1_hex($blob) : Digest::SHA::sha256_hex($blob)) eq $id
            or $differs{$path} = 1;
    }
    my @differ = sort keys %differs;
    @differ and refuse("tracked files of this tree differ from HEAD $head (" . some(@differ) . ')'
        . (defined $pinned ? ", and $pinned"
            : ": commit them or set them aside, build x0ne-engine-tlog from the new HEAD, and pin again"));
    $COMPARED = 1;
    my @read = grep { defined $READ{$_}[0] } sort keys %READ;
    my @untracked = grep { !$want{$_} } @read;
    @untracked and refuse('files this pin reads are not files of HEAD (' . some(@untracked) . ')');
    my @foreign = grep { $READ{$_}[2] != $> } @read;
    @foreign and refuse('files this pin reads are owned by another user than the one running this (uid '
        . "$>): " . some(@foreign) . '; a pin reads and rewrites only files of that user');
    my @loose = grep { $READ{$_}[1] & 022 } @read;
    @loose and refuse((@loose == 1 ? '1 file this pin reads is' : @loose . ' files this pin reads are')
        . ' writable by group or others: '
        . join(', ', map { sprintf '%s (mode %04o)', $_, $READ{$_}[1] & 07777 } @loose)
        . '; a pin reads and rewrites only files their owner alone can change, close them: chmod go-w -- '
        . join(' ', map { (my $q = $_) =~ s/'/'\\''/g; "'$q'" } @loose)
        . ' (a clone made under umask 022 has none)');
}

# Perl opens a file by its path, not from an open directory: a directory
# swapped between a check and a write would be followed. So a file is
# written only where the user running this alone can change a name: $root
# and each directory from it down to the file must be a directory, not a
# link, owned by that user and writable by neither group nor others; and
# the file itself is no link. A directory not made yet stops the walk (the
# script makes it). $fail says no: refuse, unless a write is under way.
sub safe_dirs {
    my ($root, $rel, $fail) = @_;
    $fail //= \&refuse;
    my @names = split m{/}, $rel;
    pop @names;
    my ($at, $said) = ($root, '');
    for my $name (undef, @names) {
        if (defined $name) {
            $at .= "/$name";
            $said .= ($said eq '' ? '' : '/') . $name;
        }
        my $shown = $said eq '' ? $root : $said;
        my @st = lstat $at;
        if (!@st) {
            last if defined $name;
            $fail->("$root: $!");
        }
        -l _ and $fail->("$shown is a symbolic link: $rel is written where its path says, through no link");
        -d _ or $fail->("$shown is not a directory: $rel cannot be written under it");
        $st[4] == $> or $fail->("$shown is owned by uid $st[4], not by the user running this (uid $>): "
            . "$rel is written only in directories of that user");
        $st[2] & 022 and $fail->(sprintf '%s is writable by group or others (mode %04o): %s is written only in '
            . 'directories their owner alone can change; chmod go-w it (find . -type d -perm /022 lists them all)',
            $shown, $st[2] & 07777, $rel);
    }
    -l "$root/$rel" and $fail->("$rel is a symbolic link: it is written where its path says, through no link");
}

# Refuses a file to write, $rel under $root, unless its directories are
# safe (safe_dirs) and the temporary it is written through, $rel.pin-tmp,
# does not exist, whatever it is: git does not track it, and a link left
# under that name would take the new bytes elsewhere and then the file's
# place.
sub through_no_link {
    my ($root, $rel) = @_;
    held_root($root);
    safe_dirs($root, $rel);
    lstat "$root/$rel.pin-tmp"
        and refuse("$rel.pin-tmp exists" . (-l _ ? ' (a symbolic link)' : '')
            . ": $rel is written through a new file of that name; remove it and pin again");
}

# The temporaries this run made and has not renamed yet, each with its
# device and inode and its path from the top of the tree. On any exit, an
# error or a signal included, the temporaries left are removed, each only if
# it is still the file this run made, and named. One the path no longer
# reaches (the tree was moved away, and another directory may have its name)
# is looked for from the directory the run holds open, and removed there if
# it is that file. One that is found by neither way, or whose name holds
# another file, is named and left.
#
# What the run has changed, for an exit that stops it part way: the
# directories it made (make_dir), the files it has renamed into place
# (write_files, @DONE) and which of them are new (%FRESH), under $WROOT.
# A stop (close_run) after a rename names those files and prints the
# commands that put the tree back; one before any rename removes the
# temporaries and then the directories the run made. A signal (HUP, INT,
# TERM) stops the run, except while it is held ($HOLD): from the making of
# a directory or a temporary to its entry in @MADE or %TEMP, and while the
# files are renamed; a signal held stops the run at the end of the stretch
# (release). Nothing is then made that the run would not remove, and the
# renames are made all, or, when one fails, the run names those it made.
my (%TEMP, @MADE, @DONE, %FRESH, $WROOT, $WANT, $HOLD, $SIGNAL, $CLOSED);
$SIG{$_} = sub {
    $SIGNAL //= "SIG$_[0]";
    stop_run(130) unless $HOLD;
} for qw(HUP INT TERM);
sub release {
    $HOLD = 0;
    stop_run(130) if defined $SIGNAL;
}
sub drop_temps {
    for my $t (sort keys %TEMP) {
        my ($made, $rel) = @{delete $TEMP{$t}};
        my @st = lstat $t;
        if (@st && "$st[0]:$st[1]" eq $made) {
            print STDERR unlink($t) ? "pin: removed its temporary $t\n" : "pin: its temporary $t is left: $!\n";
            next;
        }
        my $why = @st ? 'another file has its name' : 'no file has its name';
        # chdir to an open directory, then a name from it: the directory
        # held, wherever it is now.
        my @in = defined $HELD && chdir($HELD) ? lstat "$rel.pin-tmp" : ();
        if (@in && "$in[0]:$in[1]" eq $made) {
            print STDERR unlink("$rel.pin-tmp")
                ? "pin: removed its temporary $rel.pin-tmp from the directory this run holds open, which "
                    . "is no longer at the path of the tree ($why at $t)\n"
                : "pin: its temporary $rel.pin-tmp is left in the directory this run holds open, which is "
                    . "no longer at the path of the tree: $!; remove it there before the next pin\n";
            next;
        }
        print STDERR "pin: its temporary $t is no longer the file this run made ($why): left as it is\n";
    }
}

# Removes the directories this run made, the last made first, by their name
# from the directory the run holds open, wherever the tree is now, each only
# if it is still the directory the run made (its device and inode). One
# that cannot be reached that way, that another directory or file has taken
# the name of, or that cannot be removed, is named and left.
sub drop_made {
    while (defined(my $made = pop @MADE)) {
        my ($rel, $id) = @$made;
        if (!defined $HELD || !chdir $HELD) {
            print STDERR "pin: the directory $rel it made is left: the directory this run holds cannot be "
                . 'entered' . (defined $HELD ? ": $!" : '') . "; remove it before the next pin\n";
            next;
        }
        my @st = lstat $rel;
        if (!@st || !-d _ || "$st[0]:$st[1]" ne $id) {
            print STDERR "pin: $rel is no longer the directory this run made ("
                . (@st ? 'another file has its name' : 'no file has its name') . "): left as it is\n";
            next;
        }
        print STDERR rmdir($rel) ? "pin: removed the directory $rel it made\n"
            : "pin: the directory $rel it made is left: $!; remove it before the next pin\n";
    }
}

# The commands, joined for one shell, that put the tree back as it was
# before the files @DONE were renamed into place: a checkout of those git
# tracks, then the removal of the new ones and of the directories the run
# made, the last made first.
sub undo_line {
    my $q = sub { join ' ', map { (my $s = $_) =~ s/'/'\\''/g; "'$s'" } @_ };
    my @old = grep { !$FRESH{$_} } @DONE;
    my @new = grep { $FRESH{$_} } @DONE;
    return join ' && ', (@old ? 'git checkout -- ' . $q->(@old) : ()), (@new ? 'rm -- ' . $q->(@new) : ()),
        map { 'rmdir -- ' . $q->($_->[0]) } reverse @MADE;
}

# What a run that ends with $status does on its way out, once, with HUP,
# INT and TERM held: blocked, so that no new one cuts it short, and $HOLD
# for one perl has taken and not yet handed to its handler. After a rename,
# a status other than 0 names the files replaced and prints the commands
# that put the tree back; before any, it removes the temporaries left and
# the directories the run made. $why is the failure that stops the run
# ($stop of write_files). Each stop of this file runs it before its exit;
# END runs it for any other exit (a refusal of the caller, a die): perl
# unhooks its signal handlers before the END blocks
# (https://github.com/Perl/perl5/issues/15485), so there a signal not yet
# blocked would end the process.
sub close_run {
    my ($status, $why) = @_;
    $HOLD = 1;
    return if $CLOSED++;
    POSIX::sigprocmask(POSIX::SIG_BLOCK(), POSIX::SigSet->new(POSIX::SIGHUP(), POSIX::SIGINT(), POSIX::SIGTERM()));
    my $said = defined $why ? "pin: $why; stopped"
        : 'pin: stopped' . (defined $SIGNAL ? " by $SIGNAL" : " (exit $status)");
    if ($status != 0 && @DONE) {
        print STDERR $said . (@DONE == $WANT && !defined $why ? ' after every file was replaced ('
                . join(', ', @DONE) . '): the tree is pinned, but the run did not finish'
                : ': ' . join(', ', @DONE) . ' already replaced, the rest not')
            . ". To have the tree as it was, in $WROOT: " . undo_line() . "\n";
    }
    drop_temps();
    return unless $status != 0 && !@DONE;
    drop_made();
    print STDERR "$said: no file was changed\n" if defined $why;
}

# Stops the run: close_run, then exit $status.
sub stop_run {
    my ($status, $why) = @_;
    close_run($status, $why);
    exit $status;
}

END {
    my $status = $?;
    close_run($status);
    $? = $status;
}

# Makes the directory $rel under $root, 0755, for files a run writes in it,
# and notes it with its device and inode, the signals held from one to the
# other; a run that stops before its first rename removes it (drop_made).
# Each caller makes it right before write_files, with no refusal between:
# an exit there would leave the removal to END (close_run).
sub make_dir {
    my ($root, $rel) = @_;
    held_root($root);
    $WROOT = $root;
    $HOLD = 1;
    my $made = mkdir "$root/$rel", 0755;
    my $err = "$!";
    if ($made) {
        my @st = lstat "$root/$rel";
        push @MADE, [$rel, @st ? "$st[0]:$st[1]" : ''];
    }
    $made or refuse("$rel: $err");
    release();
}

# Writes the files @files, each [$rel, $bytes], under $root, in two phases.
# First every file is written whole to a new $rel.pin-tmp beside it
# (created, never an existing file, never through a symbolic link, 0600
# while it is written, flushed to disk), then given its mode: the one of
# the file it replaces without the write bits of group and others, or 0644
# for a new file, whatever the umask: what a pin writes, its owner alone
# can change before it is committed. Only when every temporary is there is
# each renamed over its file, with the signals held, as they are from the
# making of each temporary to its entry in %TEMP. The directories are
# looked at again (held_root, safe_dirs) before each temporary is made and
# before each rename.
# The callers have passed every refusal by then. A failure or a signal
# before the first rename removes every temporary and the directories the
# run made (make_dir), and stops the run (exit 1, or 130 for a signal): the
# tree is as it was. A failure after it stops the run, names the files
# replaced, and prints the commands that put the tree back; a signal then
# stops the run after the last rename, and says so with the same commands.
sub write_files {
    my ($root, @files) = @_;
    $WROOT = $root;
    $WANT = @files;
    my $stop = sub { stop_run(1, $_[0]) };
    for (@files) {
        my ($rel, $bytes) = @$_;
        my $t = "$root/$rel.pin-tmp";
        held_root($root, $stop);
        safe_dirs($root, $rel, $stop);
        $HOLD = 1;
        my $h;
        my $made = sysopen($h, $t, Fcntl::O_WRONLY | Fcntl::O_CREAT | Fcntl::O_EXCL | Fcntl::O_NOFOLLOW, 0600);
        my $err = "$!";
        if ($made) {
            my @st = stat $h;
            $TEMP{$t} = [@st ? "$st[0]:$st[1]" : '', $rel];
        }
        $made or $stop->("$t: $err");
        release();
        binmode $h;
        (print $h $bytes) && $h->flush && $h->sync && close($h) or $stop->("$t: $!");
        my @old = stat "$root/$rel";
        $FRESH{$rel} = !@old;
        chmod(@old ? $old[2] & 0755 : 0644, $t) or $stop->("$t: chmod: $!");
    }
    $HOLD = 1;
    for (@files) {
        my ($rel) = @$_;
        my $t = "$root/$rel.pin-tmp";
        held_root($root, $stop);
        safe_dirs($root, $rel, $stop);
        rename $t, "$root/$rel" or $stop->("$rel: $!");
        delete $TEMP{$t};
        push @DONE, $rel;
    }
    release();
}

# One file, written as write_files writes it.
sub write_file {
    my ($root, $rel, $bytes) = @_;
    write_files($root, [$rel, $bytes]);
}

1;
