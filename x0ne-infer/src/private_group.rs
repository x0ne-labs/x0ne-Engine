//! Whether a group is its owner's alone: the test Debian's OpenSSH makes
//! before it accepts a file or a directory its group can write
//! (`secure_permissions`, `debian/patches/user-group-modes.patch`, Colin
//! Watson, read in openssh 1:10.0p1-7+deb13u4; OpenSSH bug 1060, closed
//! WONTFIX upstream). Debian and Ubuntu give each user a group of their own
//! (`USERGROUPS_ENAB yes`) and a umask of 002, so what a user makes is
//! writable by that group: harmless while no one else is in it.
//!
//! A group's members, counted as that patch counts them: the accounts whose
//! primary group it is (the whole user database, walked) and the names its
//! own entry lists (`gr_mem`). The group is its owner's alone when every
//! account of the first kind has the owner's uid, every name of the second
//! is the owner's name, and one of the two names someone. A group with no
//! member, one the database does not hold, a database that cannot be read:
//! not alone, refused by the caller, with why.
//!
//! What the databases say is what root set up. A process root gave the
//! group to without writing it there (setgroups, a service's supplementary
//! groups) is not seen, nor is a session that kept the group after root
//! took its user out of it; a user database that does not list every
//! account when walked (an NSS source that does not enumerate) hides the
//! accounts it leaves out. OpenSSH under Debian reads them the same way.
//!
//! The group bits of a mode are not always the group's: on an object with
//! an extended POSIX access ACL they are the ACL's mask, which also bounds
//! the users and groups the ACL names (acl(5)). Such an ACL is read here
//! ([`access_acl`], [`base_acl_only`]); its caller refuses group write
//! through one that names more than the owner, the group and others.

/// A group as the database holds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Group {
    pub name: String,
    /// The names its entry lists (`gr_mem`).
    pub listed: Vec<String>,
}

/// The user and group databases, as [`alone`] reads them.
pub(crate) trait Accounts {
    /// The group `gid`, None if the database holds none.
    fn group(&self, gid: u32) -> Result<Option<Group>, String>;
    /// The accounts whose primary group is `gid`: name and uid.
    fn primary(&self, gid: u32) -> Result<Vec<(String, u32)>, String>;
    /// The name of the account `uid`, None if the database holds none.
    fn user(&self, uid: u32) -> Result<Option<String>, String>;
}

/// Ok when the group `gid` has one member, `owner`, as Debian's OpenSSH
/// counts its members; otherwise why not, a clause that follows "writable
/// by its group, and": "its group <name> (gid <n>) has another member:
/// <name>", "has no member", "is not in the group database", or that the
/// databases could not be read.
pub(crate) fn alone(db: &dyn Accounts, gid: u32, owner: u32) -> Result<(), String> {
    let unread = |e: String| format!("its group (gid {gid}) could not be looked up: {e}");
    let Some(group) = db.group(gid).map_err(unread)? else {
        return Err(format!(
            "its group (gid {gid}) is not in the group database"
        ));
    };
    let named = format!("its group {} (gid {gid})", group.name);
    let primary = db.primary(gid).map_err(|e| {
        format!("the accounts whose primary group is {named} could not be listed: {e}")
    })?;
    if let Some((name, uid)) = primary.iter().find(|(_, uid)| *uid != owner) {
        return Err(format!(
            "{named} has another member: {name} (uid {uid}), whose primary group it is"
        ));
    }
    if !group.listed.is_empty() {
        let me = db
            .user(owner)
            .map_err(|e| format!("its owner (uid {owner}) could not be looked up: {e}"))?
            .ok_or_else(|| {
                format!("{named} lists members, and its owner (uid {owner}) is in no account")
            })?;
        if let Some(other) = group.listed.iter().find(|n| **n != me) {
            return Err(format!("{named} has another member: {other}"));
        }
    }
    if primary.is_empty() && group.listed.is_empty() {
        return Err(format!("{named} has no member"));
    }
    Ok(())
}

/// The system's databases, through NSS (`nsswitch.conf`): getgrgid_r and
/// getpwuid_r, which are reentrant, and the user database walked by
/// setpwent, getpwent_r and endpwent under [`WALK`].
pub(crate) struct System;

/// The walk of the user database has one position per process (setpwent
/// rewinds it for every thread): two walks at once would share it and miss
/// accounts. Every walk of this process holds this lock; nothing else the
/// Engine links walks it (getpwent and setpwent are called nowhere else).
static WALK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The first buffer of a lookup, then doubled on ERANGE up to [`MAX_BUF`].
const FIRST_BUF: usize = 16 * 1024;
const MAX_BUF: usize = 1 << 20;

/// The string at `p`, NUL-terminated.
///
/// # Safety
/// `p` is null or points to a NUL-terminated string alive for the call.
unsafe fn text(p: *const libc::c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: the caller's.
    unsafe { std::ffi::CStr::from_ptr(p) }
        .to_string_lossy()
        .into_owned()
}

/// An error number a lookup returned, as text.
fn errno(e: libc::c_int) -> String {
    std::io::Error::from_raw_os_error(e).to_string()
}

impl Accounts for System {
    fn group(&self, gid: u32) -> Result<Option<Group>, String> {
        let mut buf = vec![0_u8; FIRST_BUF];
        loop {
            let mut gr = std::mem::MaybeUninit::<libc::group>::uninit();
            let mut out: *mut libc::group = std::ptr::null_mut();
            // SAFETY: `gr` and `out` are writable, `buf` is writable for its
            // length; all alive for the call.
            let rc = unsafe {
                libc::getgrgid_r(
                    gid,
                    gr.as_mut_ptr(),
                    buf.as_mut_ptr().cast(),
                    buf.len(),
                    &mut out,
                )
            };
            match rc {
                0 if out.is_null() => return Ok(None),
                0 => {
                    // SAFETY: getgrgid_r succeeded, so it filled `gr`, whose
                    // strings and member array point into `buf`, alive here.
                    let gr = unsafe { gr.assume_init() };
                    // SAFETY: as above.
                    let name = unsafe { text(gr.gr_name) };
                    let mut listed = Vec::new();
                    let mut at = gr.gr_mem;
                    while !at.is_null() {
                        // SAFETY: `gr_mem` is an array of pointers ended by a
                        // null one, in `buf`; `at` has not passed that end.
                        let member = unsafe { *at };
                        if member.is_null() {
                            break;
                        }
                        // SAFETY: a member is a NUL-terminated string in `buf`.
                        listed.push(unsafe { text(member) });
                        // SAFETY: `member` was not the null that ends the
                        // array, so the next element is in it.
                        at = unsafe { at.add(1) };
                    }
                    return Ok(Some(Group { name, listed }));
                }
                libc::ERANGE if buf.len() < MAX_BUF => buf.resize(buf.len() * 2, 0),
                e => return Err(errno(e)),
            }
        }
    }

    fn primary(&self, gid: u32) -> Result<Vec<(String, u32)>, String> {
        let _walk = WALK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut size = FIRST_BUF;
        loop {
            let walked = walk_users(gid, size);
            // SAFETY: no precondition; the walk it ends is this lock's.
            unsafe { libc::endpwent() };
            match walked {
                // A longer entry: the walk begins again with a larger
                // buffer, rather than trust each source to give the entry
                // it could not fit once more.
                Err(libc::ERANGE) if size < MAX_BUF => size *= 2,
                Err(e) => return Err(errno(e)),
                Ok(found) => return Ok(found),
            }
        }
    }

    fn user(&self, uid: u32) -> Result<Option<String>, String> {
        let mut buf = vec![0_u8; FIRST_BUF];
        loop {
            let mut pw = std::mem::MaybeUninit::<libc::passwd>::uninit();
            let mut out: *mut libc::passwd = std::ptr::null_mut();
            // SAFETY: as getgrgid_r in `group`.
            let rc = unsafe {
                libc::getpwuid_r(
                    uid,
                    pw.as_mut_ptr(),
                    buf.as_mut_ptr().cast(),
                    buf.len(),
                    &mut out,
                )
            };
            match rc {
                0 if out.is_null() => return Ok(None),
                0 => {
                    // SAFETY: getpwuid_r succeeded, so it filled `pw`, whose
                    // strings point into `buf`, alive here.
                    let pw = unsafe { pw.assume_init() };
                    // SAFETY: as above.
                    return Ok(Some(unsafe { text(pw.pw_name) }));
                }
                libc::ERANGE if buf.len() < MAX_BUF => buf.resize(buf.len() * 2, 0),
                e => return Err(errno(e)),
            }
        }
    }
}

/// The accounts whose primary group is `gid`, the user database walked from
/// its start with a buffer of `size` bytes; the error number that stopped
/// it otherwise. The caller holds [`WALK`] and ends the walk (endpwent).
fn walk_users(gid: u32, size: usize) -> Result<Vec<(String, u32)>, libc::c_int> {
    let mut buf = vec![0_u8; size];
    let mut found = Vec::new();
    // SAFETY: no precondition; the walk it rewinds is the caller's lock's.
    unsafe { libc::setpwent() };
    loop {
        let mut pw = std::mem::MaybeUninit::<libc::passwd>::uninit();
        let mut out: *mut libc::passwd = std::ptr::null_mut();
        // SAFETY: `pw` and `out` are writable, `buf` is writable for its
        // length; all alive for the call.
        let rc = unsafe {
            libc::getpwent_r(
                pw.as_mut_ptr(),
                buf.as_mut_ptr().cast(),
                buf.len(),
                &mut out,
            )
        };
        match rc {
            0 if !out.is_null() => {
                // SAFETY: getpwent_r gave an entry, so it filled `pw`, whose
                // strings point into `buf`, alive here.
                let pw = unsafe { pw.assume_init() };
                if pw.pw_gid == gid {
                    // SAFETY: as above.
                    found.push((unsafe { text(pw.pw_name) }, pw.pw_uid));
                }
            }
            // The end of the database.
            0 | libc::ENOENT => return Ok(found),
            e => return Err(e),
        }
    }
}

/// The extended attribute that holds an object's POSIX access ACL.
const ACL_ACCESS: &std::ffi::CStr = c"system.posix_acl_access";
/// Its format (linux/posix_acl_xattr.h): a little-endian u32 version, 2,
/// then entries of a u16 tag, a u16 permission and a u32 id.
const ACL_VERSION: u32 = 2;
const ACL_USER_OBJ: u16 = 0x01;
const ACL_USER: u16 = 0x02;
const ACL_GROUP_OBJ: u16 = 0x04;
const ACL_GROUP: u16 = 0x08;
const ACL_MASK: u16 = 0x10;
const ACL_OTHER: u16 = 0x20;
/// The largest extended attribute Linux keeps (XATTR_SIZE_MAX).
const MAX_XATTR: usize = 64 * 1024;

/// The access ACL of the object open as `f` (fgetxattr of
/// `system.posix_acl_access` on the descriptor, never a path): None when
/// it has none (ENODATA) or its file system keeps none (ENOTSUP); the error
/// otherwise.
pub(crate) fn access_acl(f: &std::fs::File) -> std::io::Result<Option<Vec<u8>>> {
    use std::os::fd::AsRawFd as _;
    let mut buf = vec![0_u8; MAX_XATTR];
    // SAFETY: `f` is an open descriptor, the name a NUL-terminated string,
    // `buf` writable for its length; all alive for the call.
    let n = unsafe {
        libc::fgetxattr(
            f.as_raw_fd(),
            ACL_ACCESS.as_ptr(),
            buf.as_mut_ptr().cast(),
            buf.len(),
        )
    };
    let Ok(n) = usize::try_from(n) else {
        let e = std::io::Error::last_os_error();
        return match e.raw_os_error() {
            Some(libc::ENODATA | libc::ENOTSUP) => Ok(None),
            _ => Err(e),
        };
    };
    buf.truncate(n);
    Ok(Some(buf))
}

/// The permission bits of an ACL entry, as getfacl writes them.
fn rwx(perm: u16) -> String {
    [(4, 'r'), (2, 'w'), (1, 'x')]
        .iter()
        .map(|&(bit, c)| if perm & bit != 0 { c } else { '-' })
        .collect()
}

/// Ok when the access ACL `x` (its xattr bytes) has the three base entries
/// alone, owner, group and others, which the mode already says; otherwise
/// why not, a clause that follows "writable by its group, and": the
/// entries it names besides, each with its permissions. A named user or
/// group gets what its entry and the mask both give, and the group bits of
/// the mode are then the mask: group write would let them write.
pub(crate) fn base_acl_only(x: &[u8]) -> Result<(), String> {
    let unread = || {
        format!(
            "its access ACL is not one this check reads ({} bytes)",
            x.len()
        )
    };
    let (Some(head), Some(body)) = (x.get(..4), x.get(4..)) else {
        return Err(unread());
    };
    let (entries, rest) = body.as_chunks::<8>();
    if !rest.is_empty() {
        return Err(unread());
    }
    let version = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
    if version != ACL_VERSION {
        return Err(format!(
            "its access ACL is of version {version}, not {ACL_VERSION}"
        ));
    }
    let mut more = Vec::new();
    for e in entries {
        let tag = u16::from_le_bytes([e[0], e[1]]);
        let perm = rwx(u16::from_le_bytes([e[2], e[3]]));
        let id = u32::from_le_bytes([e[4], e[5], e[6], e[7]]);
        match tag {
            ACL_USER_OBJ | ACL_GROUP_OBJ | ACL_OTHER => {}
            ACL_USER => more.push(format!("user {id} {perm}")),
            ACL_GROUP => more.push(format!("group {id} {perm}")),
            ACL_MASK => more.push(format!("mask {perm}")),
            t => more.push(format!("tag {t:#x}")),
        }
    }
    if more.is_empty() {
        return Ok(());
    }
    Err(format!(
        "its access ACL names more than its owner, group and others ({}): the group bits of \
         its mode are then the ACL's mask, which lets those it names write",
        more.join(", ")
    ))
}

/// The xattr bytes of the access ACL of `entries` (tag, permission bits,
/// id), as the tests write and read it.
#[cfg(test)]
pub(crate) fn acl_bytes(entries: &[(u16, u16, u32)]) -> Vec<u8> {
    let mut x = ACL_VERSION.to_le_bytes().to_vec();
    for &(tag, perm, id) in entries {
        x.extend_from_slice(&tag.to_le_bytes());
        x.extend_from_slice(&perm.to_le_bytes());
        x.extend_from_slice(&id.to_le_bytes());
    }
    x
}

/// An access ACL that gives `uid` read, write and search, the mask too:
/// `setfacl -m u:<uid>:rwx` on a directory of mode 0755 (which it makes
/// 0775).
#[cfg(test)]
pub(crate) fn acl_naming(uid: u32) -> Vec<u8> {
    const ANY: u32 = u32::MAX;
    acl_bytes(&[
        (ACL_USER_OBJ, 7, ANY),
        (ACL_USER, 7, uid),
        (ACL_GROUP_OBJ, 5, ANY),
        (ACL_MASK, 7, ANY),
        (ACL_OTHER, 5, ANY),
    ])
}

/// The base entries alone: owner rwx, group rwx, others r-x (0775).
#[cfg(test)]
pub(crate) fn acl_base() -> Vec<u8> {
    const ANY: u32 = u32::MAX;
    acl_bytes(&[
        (ACL_USER_OBJ, 7, ANY),
        (ACL_GROUP_OBJ, 7, ANY),
        (ACL_OTHER, 5, ANY),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A database of one group, `gid` 1000 named `team`: the accounts whose
    /// primary group it is, the names its entry lists, and the accounts.
    struct Fake {
        group: Result<Option<Group>, String>,
        primary: Result<Vec<(String, u32)>, String>,
        users: Vec<(u32, String)>,
    }

    impl Accounts for Fake {
        fn group(&self, gid: u32) -> Result<Option<Group>, String> {
            assert_eq!(gid, 1000);
            self.group.clone()
        }
        fn primary(&self, gid: u32) -> Result<Vec<(String, u32)>, String> {
            assert_eq!(gid, 1000);
            self.primary.clone()
        }
        fn user(&self, uid: u32) -> Result<Option<String>, String> {
            Ok(self
                .users
                .iter()
                .find(|(u, _)| *u == uid)
                .map(|(_, n)| n.clone()))
        }
    }

    fn team(primary: &[(&str, u32)], listed: &[&str]) -> Fake {
        Fake {
            group: Ok(Some(Group {
                name: "team".into(),
                listed: listed.iter().map(|s| String::from(*s)).collect(),
            })),
            primary: Ok(primary
                .iter()
                .map(|(n, u)| (String::from(*n), *u))
                .collect()),
            users: vec![(1000, "me".into()), (1001, "mallory".into())],
        }
    }

    /// SECURITY: Debian's count. The group is the owner's alone when its
    /// one member, by primary group, by its entry's list, or both, is the
    /// owner (by uid: two names of one uid are one account to the kernel).
    /// Another account whose primary group it is, another name listed, no
    /// member at all, a name listed while the owner is in no account: not
    /// alone, the member named.
    #[test]
    fn a_group_is_its_owners_alone_only_with_the_owner_as_one_member() {
        for db in [
            team(&[("me", 1000)], &[]),
            team(&[], &["me"]),
            team(&[("me", 1000)], &["me"]),
            team(&[("me", 1000), ("me-too", 1000)], &[]),
        ] {
            alone(&db, 1000, 1000).unwrap();
        }
        let refused = |db: Fake, owner: u32, said: &str| {
            let why = alone(&db, 1000, owner).unwrap_err();
            assert!(why.contains(said), "{said}: {why}");
        };
        refused(
            team(&[("me", 1000), ("mallory", 1001)], &[]),
            1000,
            "its group team (gid 1000) has another member: mallory (uid 1001), whose primary group it is",
        );
        refused(
            team(&[("me", 1000)], &["me", "mallory"]),
            1000,
            "its group team (gid 1000) has another member: mallory",
        );
        refused(team(&[], &["mallory"]), 1000, "has another member: mallory");
        refused(
            team(&[], &[]),
            1000,
            "its group team (gid 1000) has no member",
        );
        refused(
            team(&[("me", 1000)], &[]),
            1001,
            "has another member: me (uid 1000)",
        );
        refused(
            team(&[], &["me"]),
            1002,
            "lists members, and its owner (uid 1002) is in no account",
        );
    }

    /// SECURITY: a database that cannot answer refuses: no group of that
    /// gid, or an error of the group or the user database, said.
    #[test]
    fn a_group_the_databases_cannot_give_is_no_ones_alone() {
        let mut db = team(&[("me", 1000)], &[]);
        db.group = Ok(None);
        let why = alone(&db, 1000, 1000).unwrap_err();
        assert!(
            why.contains("its group (gid 1000) is not in the group database"),
            "{why}"
        );
        db.group = Err("Connection refused".into());
        let why = alone(&db, 1000, 1000).unwrap_err();
        assert!(
            why.contains("could not be looked up: Connection refused"),
            "{why}"
        );
        let mut db = team(&[("me", 1000)], &[]);
        db.primary = Err("Input/output error".into());
        let why = alone(&db, 1000, 1000).unwrap_err();
        assert!(
            why.contains("could not be listed: Input/output error"),
            "{why}"
        );
    }

    /// The system's databases, read: the group of this process and this
    /// user's name. What they hold is the host's; that they answer, and
    /// agree with each other, is not.
    #[test]
    fn the_systems_databases_answer() {
        // SAFETY: getegid and geteuid have no preconditions.
        let (gid, uid) = unsafe { (libc::getegid(), libc::geteuid()) };
        let me = System.user(uid).unwrap();
        let primary = System.primary(gid).unwrap();
        if primary.iter().any(|(_, u)| *u == uid) {
            assert!(me.is_some_and(|n| !n.is_empty()), "{primary:?}");
        }
        System.group(gid).unwrap();
        // Two walks at once, from two threads, see the same accounts.
        let both = std::thread::scope(|s| {
            let a = s.spawn(|| System.primary(gid).unwrap());
            let b = s.spawn(|| System.primary(gid).unwrap());
            (a.join().unwrap(), b.join().unwrap())
        });
        assert_eq!(both.0, primary);
        assert_eq!(both.1, primary);
    }

    /// SECURITY: an access ACL passes with its three base entries alone. A
    /// named user, a named group, a mask, a tag this check does not know, a
    /// version or a length it does not read: refused, each named with its
    /// permissions.
    #[test]
    fn an_access_acl_passes_with_its_base_entries_alone() {
        base_acl_only(&acl_base()).unwrap();
        let why = base_acl_only(&acl_naming(65534)).unwrap_err();
        assert!(
            why.contains("names more than its owner, group and others (user 65534 rwx, mask rwx)"),
            "{why}"
        );
        for (entries, said) in [
            (vec![(ACL_GROUP, 2, 50)], "group 50 -w-"),
            (vec![(ACL_MASK, 5, u32::MAX)], "mask r-x"),
            (vec![(0x40, 0, 0)], "tag 0x40"),
        ] {
            let why = base_acl_only(&acl_bytes(&entries)).unwrap_err();
            assert!(why.contains(said), "{said}: {why}");
        }
        let mut other = acl_base();
        other[0] = 3;
        let why = base_acl_only(&other).unwrap_err();
        assert!(why.contains("version 3, not 2"), "{why}");
        for x in [&acl_base()[..3], &acl_base()[..7]] {
            let why = base_acl_only(x).unwrap_err();
            assert!(why.contains("not one this check reads"), "{why}");
        }
    }

    /// The access ACL read on a descriptor: none on a new file, and, where
    /// the file system keeps ACLs, the bytes written, which the kernel
    /// accepts as an ACL naming another user (and shows as group bits).
    #[test]
    fn an_access_acl_is_read_on_the_descriptor() {
        use std::os::unix::ffi::OsStrExt as _;
        let dir = tempfile::tempdir().unwrap();
        let open = || std::fs::File::open(dir.path()).unwrap();
        assert_eq!(access_acl(&open()).unwrap(), None);
        let path = std::ffi::CString::new(dir.path().as_os_str().as_bytes()).unwrap();
        let acl = acl_naming(65534);
        // SAFETY: both strings are NUL-terminated and `acl` readable for its
        // length; all alive for the call.
        let set = unsafe {
            libc::setxattr(
                path.as_ptr(),
                ACL_ACCESS.as_ptr(),
                acl.as_ptr().cast(),
                acl.len(),
                0,
            )
        };
        if set != 0 {
            let e = std::io::Error::last_os_error();
            eprintln!("skipped: this file system keeps no access ACL here: {e}");
            return;
        }
        assert_eq!(access_acl(&open()).unwrap(), Some(acl));
    }
}
