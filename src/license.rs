//! License activation, verification, library unlocks, and execution limits.

use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    marker::PhantomData,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering::Relaxed},
    },
};
#[cfg(not(target_arch = "wasm32"))]
use std::{
    env,
    fs::{DirBuilder, File, OpenOptions, TryLockError},
    io::{self, Read, Write},
    net::{TcpStream, ToSocketAddrs},
    path::{Path, PathBuf},
    process::abort,
    sync::{LazyLock, Mutex},
    time::Duration,
};

#[cfg(any(test, debug_assertions))]
use data_encoding::BASE64URL_NOPAD;
#[cfg(not(target_arch = "wasm32"))]
use directories::ProjectDirs;
#[cfg(any(test, debug_assertions))]
use ed25519_compact::{PublicKey, Signature};
use once_cell::sync::OnceCell;
#[cfg(not(target_arch = "wasm32"))]
use signed::{Purpose, verify};
use tinyjson::JsonValue;

pub(crate) const SYMBOLICA_PUBLIC_KEY: &str = "Symbol0xSzzb9RiGMF9hUS-YG6mM0aptGeWJ6gZ5syI";

const OUTDATED_LICENSE_KEY_ERROR: &str =
    "┌────────────────────────────────────────────────────────┐
│ The Symbolica license key format is outdated.          │
│ Renew your key at https://symbolica.io/license/        │
└────────────────────────────────────────────────────────┘";

static LICENSE_KEY: OnceCell<String> = OnceCell::new();
#[cfg(not(target_arch = "wasm32"))]
static LICENSE_MANAGER: OnceCell<LicenseManager> = OnceCell::new();
static LICENSED: AtomicBool = LicenseManager::init();
#[cfg(not(target_arch = "wasm32"))]
static APPLICATION_LICENSED: LazyLock<Arc<AtomicBool>> =
    LazyLock::new(|| Arc::new(AtomicBool::new(false)));

std::thread_local! {
    static INTERNAL_LICENSE_BYPASS_DEPTH: Cell<usize> = const { Cell::new(0) };
}

#[allow(dead_code)]
pub(crate) struct InternalLicenseBypassGuard;

impl InternalLicenseBypassGuard {
    #[allow(dead_code)]
    pub(crate) fn new() -> Self {
        INTERNAL_LICENSE_BYPASS_DEPTH.with(|depth| {
            depth.set(
                depth
                    .get()
                    .checked_add(1)
                    .expect("license bypass scope nesting overflow"),
            );
        });
        Self
    }
}

impl Drop for InternalLicenseBypassGuard {
    fn drop(&mut self) {
        INTERNAL_LICENSE_BYPASS_DEPTH.with(|depth| {
            let current = depth.get();
            debug_assert!(current > 0, "unbalanced license bypass scope");
            depth.set(current.saturating_sub(1));
        });
    }
}

#[allow(dead_code)]
pub(crate) fn bypass_license_check_internal() -> InternalLicenseBypassGuard {
    InternalLicenseBypassGuard::new()
}

/// Manage the license of the Symbolica instance.
#[allow(dead_code)]
pub struct LicenseManager {
    has_license: bool,
}

#[cfg(not(target_arch = "wasm32"))]
struct RestrictedThreadPermit {
    pid: u32,
    thread: std::thread::ThreadId,
    _lock: File,
}

/// The process and thread that hold the restricted thread permit in this process.
///
/// The file lock alone is not enough, as changing `SYMBOLICA_LOCK_DIR` or replacing the lock
/// file would let a second thread of the same process take another lock.
#[cfg(not(target_arch = "wasm32"))]
static RESTRICTED_THREAD_HOLDER: Mutex<Option<(u32, std::thread::ThreadId)>> = Mutex::new(None);

#[cfg(not(target_arch = "wasm32"))]
impl Drop for RestrictedThreadPermit {
    fn drop(&mut self) {
        let mut holder = RESTRICTED_THREAD_HOLDER
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if *holder == Some((self.pid, self.thread)) {
            *holder = None;
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
std::thread_local! {
    static RESTRICTED_THREAD_PERMIT: RefCell<Option<RestrictedThreadPermit>> = const { RefCell::new(None) };
}

/// Runtime capabilities that depend on the current target and enabled features.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutionCapabilities {
    /// Whether this build requires a Symbolica license before unrestricted use.
    pub license_required: bool,
    /// Whether this instance is currently considered licensed.
    pub is_licensed: bool,
    /// Maximum number of worker threads Symbolica should use for licensed-gated parallel paths.
    pub max_threads: usize,
    /// Whether native code generation and shared-library evaluator loading are available.
    pub native_code_generation: bool,
    /// Whether the built-in license server networking path is available.
    pub license_networking: bool,
}

#[cfg(not(target_arch = "wasm32"))]
const RESTRICTED_THREAD_WARNING: &str = "┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ Cannot start another restricted Symbolica thread while this user's thread allowance is in use.   │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘"
;

#[cfg(not(target_arch = "wasm32"))]
const RESOLVE_ERROR: &str = "
┌───────────────────────────────────────────────────────────┐
│ Could not resolve the IP of the Symbolica license server. │
│                                                           │
│ Please check your DNS configuration.                      │
└───────────────────────────────────────────────────────────┘";

#[cfg(not(target_arch = "wasm32"))]
const CONNECTION_ERROR: &str = "
┌────────────────────────────────────────────────┐
│ Could not connect to Symbolica license server. │
│                                                │
│ Some networks block traffic to uncommon ports. │
│ Consider switching networks or using a VPN.    │
└────────────────────────────────────────────────┘";

#[cfg(not(target_arch = "wasm32"))]
const NETWORK_ERROR: &str = "
┌───────────────────────────────────────────────────┐
│ Connection to Symbolica license server timed out. │
│                                                   │
│ Please check your network configuration.          │
└───────────────────────────────────────────────────┘";

#[cfg(not(target_arch = "wasm32"))]
const MISSING_LICENSE_ERROR: &str = "
┌───────────────────────────────┐
│ Symbolica license key missing │
└───────────────────────────────┘";

impl Default for LicenseManager {
    fn default() -> Self {
        Self::new()
    }
}

/// Set the Symbolica application license key for this Rust crate.
///
/// License the entire Symbolica instance for your application. For a library whose users'
/// unrelated code should remain unlicensed, use [`crate::set_library_key!`] instead.
///
/// Obtaining and using an application key requires a separate agreement with Symbolica.
/// Contact <license@symbolica.io> to arrange one. Possessing a copied or stolen key
/// does not authorize its use, even if Symbolica accepts it.
///
/// Regular users should call [LicenseManager::set_license_key] instead.
///
/// A perpetual application key (`SPO-...-v3.1-...`) works offline forever for its
/// Symbolica release line (here 3.1 and all its patch releases) and every earlier
/// release. Newer Symbolica releases need the key's subscription to be confirmed online.
///
/// # Examples
///
/// ```no_run
/// symbolica::set_application_key!("YOUR_APPLICATION_KEY");
/// ```
#[macro_export]
macro_rules! set_application_key {
    ($key:literal) => {{
        $crate::license::LicenseManager::set_application_key($key, env!("CARGO_CRATE_NAME"))
            .unwrap_or_else(|e| panic!("{}", e));
    }};
}

/// Set the Symbolica library key for this Rust crate.
///
/// Obtaining and using a library key requires a separate agreement with Symbolica.
/// Contact <license@symbolica.io> to arrange one. Possessing a copied or stolen key
/// does not authorize its use, even if Symbolica accepts it.
///
/// Let users run your library without their own Symbolica license. Use a key issued for
/// your crate, keep the returned [`LibraryUnlock`] private, and call its `unlock()` method
/// for each library operation and worker thread that uses Symbolica.
///
/// Expired keys synchronously check for an online extension. If renewal cannot
/// be confirmed, registration warns and succeeds with a disabled unlock; the
/// library can still run on one core, or use the user's separate valid license.
/// Explicit revocation also warns and falls back. Renew the key to keep using it offline.
///
/// A perpetual library key (`SPU-...-v3.1-...`) works offline forever for its Symbolica
/// release line (here 3.1 and all its patch releases) and every earlier release. Pin
/// your Symbolica dependency to that line (for example `symbolica = "~3.1"`): newer
/// releases need the key's subscription to be confirmed online.
///
/// # Examples
///
/// ```no_run
/// use std::sync::LazyLock;
/// use symbolica::{license::LibraryUnlock, set_library_key};
///
/// // WARNING: do not use `pub` scope to prevent key leakage
/// pub(crate) static UNLOCK: LazyLock<LibraryUnlock> = LazyLock::new(|| {
///     set_library_key!("YOUR_KEY").unwrap()
/// });
///
/// fn main() {
///     let _unlock = UNLOCK.unlock();
/// }
/// ```
#[macro_export]
macro_rules! set_library_key {
    ($key:expr) => {{ $crate::license::LibraryUnlock::for_crate($key, env!("CARGO_CRATE_NAME")) }};
}

impl LicenseManager {
    #[inline]
    fn is_library_unlocked() -> bool {
        if current_thread_is_unlocked() {
            return true;
        }

        #[cfg(any(feature = "python_api", feature = "python_export"))]
        {
            if crate::api::python::has_library_unlock_frame() {
                return true;
            }
        }

        false
    }

    #[inline]
    fn is_check_bypassed() -> bool {
        INTERNAL_LICENSE_BYPASS_DEPTH.with(|depth| depth.get() != 0) || Self::is_library_unlocked()
    }

    /// Create a new license manager.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn new() -> LicenseManager {
        LICENSED.store(true, Relaxed);
        LicenseManager { has_license: true }
    }

    /// Create a new license manager.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn new() -> LicenseManager {
        match Self::check_license_key() {
            Ok(()) => {
                return LicenseManager { has_license: true };
            }
            Err(e) => {
                if !e.contains("missing") {
                    eprintln!("{e}");
                }
            }
        }

        if env::var("SYMBOLICA_HIDE_BANNER").is_err() {
            use std::io::IsTerminal;

            let styled = std::io::stdout().is_terminal()
                && env::var_os("NO_COLOR").is_none()
                && env::var_os("TERM").is_some_and(|term| term != "dumb");
            let (accent, bold, reset) = if styled {
                ("\x1b[36m", "\x1b[1m", "\x1b[0m")
            } else {
                ("", "", "")
            };
            println!(
                "┌────────────────────────────────────────────────────────┐
│ You are running a restricted Symbolica instance.       │
│                                                        │
│ For non-commercial use only, limited to one            │
│ Symbolica thread per user.                             │
│                                                        │
├─ {accent}Unlock all cores{reset} ─────────────────────────────────────┤
│                                                        │
│ {bold}Hobbyists and students: free annual key{reset}                │
│ https://symbolica.io/license/#get-hobbyist-license     │
│                                                        │
│ {bold}Free 30-day professional trial:{reset}                        │
│ https://symbolica.io/license/#get-trial-license        │
│                                                        │
└────────────────────────────────────────────────────────┘"
            );
        }

        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build_global();

        LicenseManager { has_license: false }
    }

    /// Give the calling thread the user's single restricted thread permit, or panic.
    ///
    /// A panic is enough to stop the thread: a caller that catches it holds no permit, so its
    /// next Symbolica call panics again. The checks run before the global state is
    /// initialized or locked, so the unwinding thread does not poison it for the thread that
    /// holds the permit. Code called through the C API aborts instead, as panics cannot
    /// unwind out of it.
    #[cfg(not(target_arch = "wasm32"))]
    fn acquire_restricted_thread_permit() {
        let pid = std::process::id();
        RESTRICTED_THREAD_PERMIT.with(|permit| {
            let mut permit = permit.borrow_mut();
            if permit.as_ref().is_some_and(|permit| permit.pid == pid) {
                return;
            }

            // A forked child must not share its parent's inherited lock description.
            *permit = None;

            let thread = std::thread::current().id();
            let mut holder = RESTRICTED_THREAD_HOLDER
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            // Another thread of this process holds or is acquiring the permit. A holder with
            // another process id was inherited through a fork and is ignored.
            if matches!(*holder, Some((holder_pid, _)) if holder_pid == pid) {
                drop(holder);
                panic!("{RESTRICTED_THREAD_WARNING}");
            }
            // Claim the permit and release the mutex before the file operations: a fork
            // while they run would leave the mutex locked forever in the child.
            *holder = Some((pid, thread));
            drop(holder);

            let result = try_acquire_lock("symbolica-restricted-thread-0.lock");
            if let Ok(Some(lock)) = result {
                *permit = Some(RestrictedThreadPermit {
                    pid,
                    thread,
                    _lock: lock,
                });
                return;
            }

            let mut holder = RESTRICTED_THREAD_HOLDER
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if *holder == Some((pid, thread)) {
                *holder = None;
            }
            drop(holder);

            match result {
                Ok(_) => panic!("{RESTRICTED_THREAD_WARNING}"),
                Err(error) => panic!(
                    "Could not acquire Symbolica thread permit: {error}\n{RESTRICTED_THREAD_WARNING}"
                ),
            }
        });
    }

    const fn init() -> AtomicBool {
        AtomicBool::new(false)
    }

    #[cfg(target_arch = "wasm32")]
    fn check_license_key() -> Result<(), String> {
        LICENSED.store(true, Relaxed);
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn check_license_key() -> Result<(), String> {
        let key = LICENSE_KEY
            .get()
            .cloned()
            .or(env::var("SYMBOLICA_LICENSE").ok());

        let Some(key) = key else {
            std::thread::spawn(|| {
                let mut m: HashMap<String, JsonValue> = HashMap::default();
                m.insert(
                    "version".to_owned(),
                    env!("CARGO_PKG_VERSION").to_owned().into(),
                );
                let mut v = JsonValue::from(m).stringify().unwrap();
                v.push('\n');

                if let Ok(mut stream) = Self::connect() {
                    let _ = stream.write_all(v.as_bytes());
                };
            });

            return Err(MISSING_LICENSE_ERROR.to_owned());
        };

        Self::validate_license_key(&key, Self::check_registration)?;

        LICENSED.store(true, Relaxed);
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn connect() -> Result<TcpStream, String> {
        let mut ip = ("auth.symbolica.io", 12012)
            .to_socket_addrs()
            .map_err(|e| format!("{RESOLVE_ERROR}\nError: {e}"))?;
        let Some(n) = ip.next() else {
            return Err(RESOLVE_ERROR.to_owned());
        };

        let stream = match TcpStream::connect_timeout(&n, Duration::from_secs(5)) {
            Ok(stream) => stream,
            Err(_) => {
                return Err(CONNECTION_ERROR.to_owned());
            }
        };

        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .map_err(|e| e.to_string())?;
        stream
            .set_write_timeout(Some(Duration::from_secs(5)))
            .map_err(|e| e.to_string())?;

        Ok(stream)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn check_registration(key: String) -> Result<(), String> {
        Self::request_registration(key).map_err(|rejection| rejection.message)
    }

    /// Check a key online, keeping a signed revocation for perpetual keys.
    #[cfg(not(target_arch = "wasm32"))]
    fn request_registration(key: String) -> Result<(), Rejection> {
        let mut stream = Self::connect()?;

        let mut m: HashMap<String, JsonValue> = HashMap::default();
        m.insert(
            "version".to_owned(),
            env!("CARGO_PKG_VERSION").to_owned().into(),
        );
        m.insert("license".to_owned(), key.into());
        let mut v = JsonValue::from(m).stringify().unwrap();
        v.push('\n');

        stream
            .write_all(v.as_bytes())
            .map_err(|e| format!("{NETWORK_ERROR}\nError: {e}"))?;

        let mut buf = Vec::new();
        stream
            .read_to_end(&mut buf)
            .map_err(|e| format!("{NETWORK_ERROR}\nError: {e}"))?;
        let read_str =
            std::str::from_utf8(&buf).map_err(|e| format!("{NETWORK_ERROR}\nError: {e}"))?;

        if read_str == "{\"status\":\"ok\"}\n" {
            Ok(())
        } else if read_str.is_empty() {
            Err("┌──────────────────────────────────────────┐
│ Could not activate the Symbolica license │
└──────────────────────────────────────────┘"
                .to_owned()
                .into())
        } else {
            let message: JsonValue = read_str[..read_str.len() - 1]
                .parse()
                .map_err(|e| format!("{NETWORK_ERROR}\nError: {e}"))?;
            let message_parsed: &HashMap<_, _> = message
                .get()
                .ok_or_else(|| format!("{NETWORK_ERROR}\nError: Empty response"))?;
            let status: &String = message_parsed
                .get("status")
                .and_then(JsonValue::get)
                .ok_or_else(|| format!("{NETWORK_ERROR}\nError: missing status"))?;
            let revocation = message_parsed
                .get("revocation")
                .and_then(JsonValue::get::<String>)
                .cloned();
            Err(Rejection {
                message: format!(
                    "┌──────────────────────────────────────────┐
│ Could not activate the Symbolica license │
└──────────────────────────────────────────┘
Error: {status}",
                ),
                revocation,
            })
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn validate_license_key(
        key: &str,
        check_registration: impl FnOnce(String) -> Result<(), String> + Send + 'static,
    ) -> Result<(), String> {
        if key.starts_with("S-")
            || key.starts_with("SO-")
            || key.starts_with("SU-")
            || key.strip_prefix('S').is_some_and(|body| {
                body.starts_with(|c: char| c.is_ascii_digit())
                    || (body.contains('-') && body.contains('.'))
            })
        {
            let claims = verify(key, Purpose::Offline)?;
            Self::validate_signed_registration(
                key.to_owned(),
                claims.expires_at,
                check_registration,
            )
        } else {
            if key.contains('#') || key.starts_with("SYMBOLICA_OEM_") {
                eprintln!("{}", OUTDATED_LICENSE_KEY_ERROR);
            }

            check_registration(key.to_owned())
        }
    }

    /// A signed expiry bounds offline use, not the subscription held by the server.
    #[cfg(not(target_arch = "wasm32"))]
    fn validate_signed_registration(
        key: String,
        expires_at: u32,
        check_registration: impl FnOnce(String) -> Result<(), String> + Send + 'static,
    ) -> Result<(), String> {
        Self::validate_signed_registration_at(key, expires_at, signed::now()?, check_registration)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn validate_signed_registration_at(
        key: String,
        expires_at: u32,
        now: u64,
        check_registration: impl FnOnce(String) -> Result<(), String> + Send + 'static,
    ) -> Result<(), String> {
        if now >= u64::from(expires_at) {
            check_registration(key)?;
            eprintln!(
                "Warning: the Symbolica key has expired, but its online subscription is still valid. Please renew the key to restore offline use."
            );
        } else {
            Self::check_offline_license_registration(key, check_registration);
        }
        Ok(())
    }

    /// Check revocation without delaying activation or requiring network access.
    #[cfg(not(target_arch = "wasm32"))]
    fn check_offline_license_registration(
        key: String,
        check_registration: impl FnOnce(String) -> Result<(), String> + Send + 'static,
    ) -> std::thread::JoinHandle<()> {
        std::thread::spawn(move || {
            if let Err(error) = check_registration(key)
                && Self::offline_license_is_rejected(&error)
            {
                println!("{error}");
                abort();
            }
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn offline_license_is_rejected(error: &str) -> bool {
        let error = error.to_ascii_lowercase();
        ["banned", "revoked", "expired", "unknown license"]
            .iter()
            .any(|status| error.contains(status))
    }

    /// Expired package keys synchronously check their online subscription.
    /// Rejected subscriptions disable only the package's multicore permission.
    #[cfg(not(target_arch = "wasm32"))]
    fn validate_package_registration_at(
        key: String,
        expires_at: u32,
        now: u64,
        kind: &'static str,
        enabled: Arc<AtomicBool>,
        check_registration: impl FnOnce(String) -> Result<(), String> + Send + 'static,
    ) -> Option<std::thread::JoinHandle<()>> {
        if now >= u64::from(expires_at) {
            enabled.store(false, Relaxed);
            match check_registration(key) {
                Ok(()) => {
                    enabled.store(true, Relaxed);
                    eprintln!(
                        "Warning: the Symbolica {kind} key has expired, but its online subscription is still valid. Please renew the key to restore offline use."
                    );
                }
                Err(error) => {
                    eprintln!(
                        "Warning: the Symbolica {kind} key has expired and its online extension could not be confirmed: {error}. Using single-core mode unless another valid license is available."
                    );
                }
            }
            return None;
        }
        enabled.store(true, Relaxed);
        Some(std::thread::spawn(move || {
            if let Err(error) = check_registration(key)
                && Self::offline_license_is_rejected(&error)
            {
                enabled.store(false, Relaxed);
                eprintln!(
                    "Warning: the Symbolica {kind} key was rejected: {error}. Using single-core mode unless another valid license is available."
                );
            }
        }))
    }

    /// Perpetual package keys cover a Symbolica release line forever. Covered releases
    /// activate offline and check the server in the background, where only a signed
    /// revocation disables them: network failures, unsigned rejections and an
    /// impersonated server cannot. Newer releases require the key's subscription,
    /// confirmed online like an expired dated key.
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    fn validate_perpetual_registration_at(
        key: String,
        perpetual: PerpetualClaims,
        release: signed::Version,
        public_key: &'static str,
        kind: &'static str,
        enabled: Arc<AtomicBool>,
        check_registration: impl FnOnce(String) -> Result<(), Rejection> + Send + 'static,
    ) -> Option<std::thread::JoinHandle<()>> {
        let line = perpetual.line;
        if !line.covers(release) {
            enabled.store(false, Relaxed);
            match check_registration(key) {
                Ok(()) => {
                    enabled.store(true, Relaxed);
                    eprintln!(
                        "Warning: the perpetual Symbolica {kind} key covers Symbolica {line} and earlier. Symbolica {release} is enabled by its active subscription."
                    );
                }
                Err(rejection) => {
                    eprintln!(
                        "Warning: the perpetual Symbolica {kind} key covers Symbolica {line} and earlier, and no active subscription for Symbolica {release} could be confirmed: {}. Using single-core mode unless another valid license is available. Use Symbolica {line} to keep using the perpetual license.",
                        rejection.message
                    );
                }
            }
            return None;
        }
        enabled.store(true, Relaxed);
        Some(std::thread::spawn(move || {
            if let Err(rejection) = check_registration(key)
                && Self::offline_license_is_rejected(&rejection.message)
                && rejection.revocation.as_deref().is_some_and(|revocation| {
                    signed::verify_revocation_with_key(
                        perpetual.user_id,
                        &perpetual.package,
                        revocation,
                        public_key,
                    )
                })
            {
                enabled.store(false, Relaxed);
                eprintln!(
                    "Warning: the perpetual Symbolica {kind} key was revoked: {}. Using single-core mode unless another valid license is available.",
                    rejection.message
                );
            }
        }))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn activate_application_at(
        key: String,
        expires_at: u32,
        now: u64,
        check_registration: impl FnOnce(String) -> Result<(), String> + Send + 'static,
    ) -> Option<std::thread::JoinHandle<()>> {
        Self::validate_package_registration_at(
            key,
            expires_at,
            now,
            "application",
            APPLICATION_LICENSED.clone(),
            check_registration,
        )
    }

    #[inline(always)]
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn check() {
        LICENSED.store(true, Relaxed);
    }

    #[inline(always)]
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn check() {
        if LICENSED.load(Relaxed) || APPLICATION_LICENSED.load(Relaxed) || Self::is_check_bypassed()
        {
            return;
        }

        Self::check_impl();
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn check_impl() {
        let manager = LICENSE_MANAGER.get_or_init(LicenseManager::new);

        if manager.has_license {
            return;
        }

        Self::acquire_restricted_thread_permit();
    }

    /// Set the license key. Can only be called before calling any other Symbolica functions.
    /// Valid offline keys activate immediately and are also checked with the server in the
    /// background. A server-reported ban, revocation, expiration, or unknown license terminates
    /// the process; an unavailable server does not prevent unexpired offline use. Expired signed
    /// keys require a successful subscription check and warn that the key should be renewed.
    pub fn set_license_key(key: &str) -> Result<(), String> {
        if LICENSE_KEY.get_or_init(|| key.to_owned()) != key {
            Err("Different license key cannot be set in same session")?;
        }

        Self::check_license_key()
    }

    /// Set an application license key. Prefer [`crate::set_application_key!`] to supply the crate name.
    ///
    /// Obtaining and using an application key requires a separate agreement with Symbolica.
    /// Contact <license@symbolica.io> to arrange one. Possessing a copied or stolen key
    /// does not authorize its use, even if Symbolica accepts it.
    #[cfg(target_arch = "wasm32")]
    pub fn set_application_key(_key: &str, _crate_name: &str) -> Result<(), String> {
        LICENSED.store(true, Relaxed);
        Ok(())
    }

    /// Set an application license key. Prefer [`crate::set_application_key!`] to supply the crate name.
    ///
    /// Obtaining and using an application key requires a separate agreement with Symbolica.
    /// Contact <license@symbolica.io> to arrange one. Possessing a copied or stolen key
    /// does not authorize its use, even if Symbolica accepts it.
    ///
    /// Expired application keys synchronously check for an online extension.
    /// Without confirmation, warn and continue restricted; a separate personal
    /// license remains usable. Valid keys check in the background; rejection
    /// disables only the application's multicore permission and warns.
    ///
    /// Perpetual `SPO-` keys activate offline for every Symbolica release up to their
    /// release line; newer releases require the key's subscription to be confirmed online.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn set_application_key(key: &str, crate_name: &str) -> Result<(), String> {
        let claims = verify(key, Purpose::Application(crate_name))?;
        if let Some(line) = claims.perpetual {
            Self::validate_perpetual_registration_at(
                key.to_owned(),
                PerpetualClaims {
                    user_id: claims.user_id,
                    package: crate_name.to_owned(),
                    line,
                },
                signed::Version::current(),
                SYMBOLICA_PUBLIC_KEY,
                "application",
                APPLICATION_LICENSED.clone(),
                Self::request_registration,
            );
            return Ok(());
        }
        Self::activate_application_at(
            key.to_owned(),
            claims.expires_at,
            signed::now()?,
            Self::check_registration,
        );
        Ok(())
    }

    /// Returns `true` iff this instance has a valid license key set.
    #[cfg(target_arch = "wasm32")]
    pub fn is_licensed() -> bool {
        LICENSED.store(true, Relaxed);
        true
    }

    /// Returns `true` iff this instance has a valid license key or active library unlock.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn is_licensed() -> bool {
        LICENSED.load(Relaxed)
            || APPLICATION_LICENSED.load(Relaxed)
            || Self::is_library_unlocked()
            || Self::check_license_key().is_ok()
    }

    /// Clamp a requested worker-thread count to what the current target and license allow.
    pub fn max_threads(requested: usize) -> usize {
        #[cfg(target_arch = "wasm32")]
        {
            return requested.min(1);
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            if Self::is_library_unlocked() {
                return requested;
            }

            if Self::is_licensed() {
                requested
            } else {
                requested.min(1)
            }
        }
    }

    /// Return target and licensing capabilities without requiring callers to know cfg details.
    pub fn execution_capabilities() -> ExecutionCapabilities {
        ExecutionCapabilities {
            license_required: !cfg!(target_arch = "wasm32"),
            is_licensed: Self::is_licensed(),
            max_threads: Self::max_threads(usize::MAX),
            native_code_generation: cfg!(feature = "native_code_generation"),
            license_networking: !cfg!(target_arch = "wasm32"),
        }
    }

    /// Get the current Symbolica version.
    pub fn get_version() -> &'static str {
        env!("SYMBOLICA_VERSION")
    }

    #[cfg(target_arch = "wasm32")]
    fn request_license_email(_data: HashMap<String, JsonValue>) -> Result<(), String> {
        Err("No Symbolica license key is required for WASM builds.".to_owned())
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn request_license_email(mut data: HashMap<String, JsonValue>) -> Result<(), String> {
        // Request Symbolica v3 keys regardless of the current package version.
        data.insert("version".to_owned(), JsonValue::Number(3.0));
        let mut stream = Self::connect()?;
        let mut v = JsonValue::from(data).stringify().unwrap();
        v.push('\n');

        stream
            .write_all(v.as_bytes())
            .map_err(|e| format!("{NETWORK_ERROR}\nError: {e}"))?;

        let mut buf = Vec::new();
        stream
            .read_to_end(&mut buf)
            .map_err(|e| format!("{NETWORK_ERROR}\nError: {e}"))?;
        let read_str = std::str::from_utf8(&buf).map_err(|_| "Bad server response".to_string())?;

        if read_str == "{\"status\":\"email sent\"}\n" {
            Ok(())
        } else if read_str.is_empty() {
            Err("Empty response".to_owned())
        } else {
            let message: JsonValue = read_str[..read_str.len() - 1]
                .parse()
                .map_err(|_| "Bad server response".to_string())?;
            let message_parsed: &HashMap<_, _> = message
                .get()
                .ok_or_else(|| "Bad server response".to_string())?;
            let status: &String = message_parsed
                .get("status")
                .unwrap()
                .get()
                .ok_or_else(|| "Bad server response".to_string())?;
            Err(status.clone())
        }
    }

    /// Request a key for **non-professional** use for the user `name`, that will be sent to the e-mail address
    /// `email`.
    pub fn request_hobbyist_license(name: &str, email: &str) -> Result<(), String> {
        let mut m: HashMap<String, JsonValue> = HashMap::default();
        m.insert("name".to_owned(), name.to_owned().into());
        m.insert("email".to_owned(), email.to_owned().into());
        m.insert("type".to_owned(), "hobbyist".to_owned().into());
        Self::request_license_email(m)
    }

    /// Request a key for a trial license for the user `name` working at `company`, that will be sent to the e-mail address
    /// `email`.
    pub fn request_trial_license(name: &str, email: &str, company: &str) -> Result<(), String> {
        let mut m: HashMap<String, JsonValue> = HashMap::default();
        m.insert("name".to_owned(), name.to_owned().into());
        m.insert("email".to_owned(), email.to_owned().into());
        m.insert("company".to_owned(), company.to_owned().into());
        m.insert("type".to_owned(), "trial".to_owned().into());
        Self::request_license_email(m)
    }

    /// Request a sublicense key for the user `name` working at `company` that has the site-wide license `super_license`.
    /// The key will be sent to the e-mail address `email`.
    pub fn request_sublicense(
        name: &str,
        email: &str,
        company: &str,
        super_license: &str,
    ) -> Result<(), String> {
        let mut m: HashMap<String, JsonValue> = HashMap::default();
        m.insert("name".to_owned(), name.to_owned().into());
        m.insert("email".to_owned(), email.to_owned().into());
        m.insert("company".to_owned(), company.to_owned().into());
        m.insert("type".to_owned(), "sublicense".to_owned().into());
        m.insert("super_license".to_owned(), super_license.to_owned().into());
        Self::request_license_email(m)
    }

    /// Get the license key for the account registered with the provided email address.
    pub fn get_license_key(email: &str) -> Result<(), String> {
        let mut m: HashMap<String, JsonValue> = HashMap::default();
        m.insert("email".to_owned(), email.to_owned().into());
        Self::request_license_email(m)
    }
}

#[cfg(test)]
mod license_bypass_tests {
    use super::*;

    #[test]
    fn internal_license_bypass_guard_is_nested_and_thread_local() {
        assert!(!LicenseManager::is_check_bypassed());

        let outer = bypass_license_check_internal();
        assert!(LicenseManager::is_check_bypassed());
        assert!(
            crate::parser::Token::parse("x + 1", crate::parser::ParseSettings::default()).is_ok()
        );

        {
            let _inner = InternalLicenseBypassGuard::new();
            assert!(LicenseManager::is_check_bypassed());
        }

        assert!(LicenseManager::is_check_bypassed());
        assert!(
            std::thread::spawn(|| !LicenseManager::is_check_bypassed())
                .join()
                .unwrap()
        );

        drop(outer);
        assert!(!LicenseManager::is_check_bypassed());
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod offline_license_tests {
    use super::*;

    #[test]
    fn package_expiry_and_revocation_fall_back_without_panic() {
        for kind in ["application", "library"] {
            for personal in [false, true] {
                for local_expired in [false, true] {
                    for status in [
                        "extended",
                        "expired",
                        "revoked",
                        "banned",
                        "unknown",
                        "network",
                        "throttled",
                    ] {
                        let output = std::process::Command::new(std::env::current_exe().unwrap())
                            .args([
                                "--exact",
                                "license::offline_license_tests::application_activation_child",
                                "--nocapture",
                            ])
                            .env(
                                "SYMBOLICA_TEST_APPLICATION_MODE",
                                format!("{kind}:{personal}:{local_expired}:{status}"),
                            )
                            .output()
                            .unwrap();
                        assert!(
                            output.status.success(),
                            "{kind}:{personal}:{local_expired}:{status}: {}",
                            String::from_utf8_lossy(&output.stderr)
                        );
                        let stderr = String::from_utf8_lossy(&output.stderr);
                        assert_eq!(
                            stderr.matches(&format!("{kind} key has expired")).count(),
                            usize::from(local_expired),
                            "{stderr}"
                        );
                        let rejected =
                            matches!(status, "expired" | "revoked" | "banned" | "unknown");
                        assert_eq!(
                            stderr.contains("single-core mode"),
                            status != "extended" && (local_expired || rejected),
                            "{stderr}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn application_activation_child() {
        let Ok(scenario) = std::env::var("SYMBOLICA_TEST_APPLICATION_MODE") else {
            return;
        };
        let parts: Vec<_> = scenario.split(':').collect();
        let kind = parts[0];
        let personal = parts[1] == "true";
        let expired = parts[2] == "true";
        let status = parts[3];
        let rejected = matches!(status, "expired" | "revoked" | "banned" | "unknown");
        let expected_enabled = status == "extended" || (!expired && !rejected);
        LICENSE_KEY.set("S-invalid".into()).unwrap(); // no real personal-key network requests
        LICENSED.store(personal, Relaxed);
        let expires_at = if expired { 100 } else { 101 };
        let called = Arc::new(AtomicBool::new(false));
        let called_check = called.clone();
        let caller = std::thread::current().id();
        let status = status.to_owned();
        let check = move |_| {
            assert_eq!(
                std::thread::current().id() == caller,
                expired,
                "renewal must run synchronously, revocation in the background"
            );
            called_check.store(true, Relaxed);
            match status.as_str() {
                "expired" => Err("License has expired".into()),
                "revoked" => Err("License revoked: inactive".into()),
                "banned" => Err("License banned".into()),
                "unknown" => Err("Unknown license".into()),
                "network" => Err(NETWORK_ERROR.into()),
                "throttled" => Err("Too many requests; retry in 5 minutes".into()),
                _ => Ok(()),
            }
        };
        let (enabled, worker) = if kind == "application" {
            let worker = LicenseManager::activate_application_at(
                "authenticated-key".into(),
                expires_at,
                100,
                check,
            );
            (APPLICATION_LICENSED.clone(), worker)
        } else {
            let enabled = Arc::new(AtomicBool::new(false));
            let worker = LicenseManager::validate_package_registration_at(
                "authenticated-key".into(),
                expires_at,
                100,
                "library",
                enabled.clone(),
                check,
            );
            (enabled, worker)
        };
        if expired {
            assert!(worker.is_none());
        } else {
            worker.unwrap().join().unwrap();
        }
        assert!(called.load(Relaxed));
        assert_eq!(enabled.load(Relaxed), expected_enabled);
        assert_eq!(LICENSED.load(Relaxed), personal);
        let registration = LibraryUnlock {
            enabled: if kind == "library" {
                enabled.clone()
            } else {
                Arc::new(AtomicBool::new(false))
            },
        };
        let guard = registration.unlock();
        assert_eq!(
            current_thread_is_unlocked(),
            kind == "library" && expected_enabled
        );
        assert_eq!(
            LicenseManager::max_threads(8),
            if expected_enabled || personal { 8 } else { 1 }
        );
        assert_eq!(LicenseManager::max_threads(0), 0);
        drop(guard);
        assert!(!current_thread_is_unlocked());
        if kind == "library" {
            let claims = UnlockClaims {
                package: "test".into(),
                license: "authenticated-key".into(),
                token_id: "cached-result".into(),
                expires_at,
                perpetual: None,
            };
            CHECKED_UNLOCK_LICENSES.lock().unwrap().insert(
                (std::process::id(), claims.token_id.clone()),
                enabled.clone(),
            );
            assert!(Arc::ptr_eq(
                &start_license_check(&claims).unwrap(),
                &enabled
            ));
            let outer = LibraryUnlock {
                enabled: Arc::new(AtomicBool::new(true)),
            }
            .unlock();
            drop(
                LibraryUnlock {
                    enabled: Arc::new(AtomicBool::new(false)),
                }
                .unlock(),
            );
            assert!(
                current_thread_is_unlocked(),
                "inactive guards must not disable another library's unlock"
            );
            drop(outer);
            assert!(!current_thread_is_unlocked());
            enabled.store(true, Relaxed);
            let active = registration.unlock();
            assert!(current_thread_is_unlocked());
            enabled.store(false, Relaxed);
            assert!(
                !current_thread_is_unlocked(),
                "background rejection must reach existing guards"
            );
            assert_eq!(LicenseManager::max_threads(8), if personal { 8 } else { 1 });
            drop(active);
        }
    }

    #[test]
    fn expired_key_checks_subscription_before_warning() {
        for status in ["extended", "expired", "network unavailable"] {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "license::offline_license_tests::renewal_warning_child",
                    "--nocapture",
                ])
                .env("SYMBOLICA_TEST_RENEWAL_STATUS", status)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let stderr = String::from_utf8(output.stderr).unwrap();
            assert_eq!(
                stderr.contains("Please renew the key"),
                status == "extended",
                "{stderr}"
            );
        }
    }

    #[test]
    fn renewal_warning_child() {
        let Ok(status) = std::env::var("SYMBOLICA_TEST_RENEWAL_STATUS") else {
            return;
        };
        let extended = status == "extended";
        let caller = std::thread::current().id();
        let result = LicenseManager::validate_signed_registration_at(
            "authenticated-key".to_owned(),
            100,
            100,
            move |key| {
                assert_eq!(key, "authenticated-key");
                assert_eq!(std::thread::current().id(), caller);
                if extended { Ok(()) } else { Err(status) }
            },
        );
        assert_eq!(result.is_ok(), extended);
    }

    #[test]
    fn online_license_still_checks_registration() {
        LicenseManager::validate_license_key("online-key", |key| {
            assert_eq!(key, "online-key");
            Ok(())
        })
        .unwrap();
        assert_eq!(
            LicenseManager::validate_license_key("online-key", |_| Err("expired".to_owned())),
            Err("expired".to_owned())
        );
    }

    #[test]
    fn offline_registration_runs_in_background_and_sends_the_full_key() {
        let (started, receive_started) = std::sync::mpsc::channel();
        let (finish, receive_finish) = std::sync::mpsc::channel();
        let key = "S-123-2030.01.01-signature";
        let caller = std::thread::current().id();
        let worker =
            LicenseManager::check_offline_license_registration(key.to_owned(), move |key| {
                assert_ne!(std::thread::current().id(), caller);
                started.send(key).unwrap();
                receive_finish.recv_timeout(Duration::from_secs(5)).unwrap();
                Ok(())
            });
        assert_eq!(
            receive_started
                .recv_timeout(Duration::from_secs(5))
                .unwrap(),
            key
        );
        // Activation can continue even while the server request has not completed.
        finish.send(()).unwrap();
        worker.join().unwrap();
    }

    #[test]
    fn offline_registration_tolerates_network_and_unrecognized_errors() {
        for error in [
            RESOLVE_ERROR,
            CONNECTION_ERROR,
            NETWORK_ERROR,
            "Empty response",
            "Server unavailable",
        ] {
            assert!(!LicenseManager::offline_license_is_rejected(error));
            LicenseManager::check_offline_license_registration(
                "offline-key".to_owned(),
                move |_| Err(error.to_owned()),
            )
            .join()
            .unwrap();
        }
    }

    #[test]
    fn offline_registration_recognizes_server_rejections() {
        for status in [
            "License banned",
            "License REVOKED",
            "License expired",
            "Unknown license",
        ] {
            // check_registration wraps server statuses in the activation error message.
            let error = format!("Could not activate the Symbolica license\nError: {status}");
            assert!(LicenseManager::offline_license_is_rejected(&error));
        }
    }
}

#[cfg(any(test, debug_assertions))]
const TEST_UNLOCK_PUBLIC_KEY: &str = "FTlMMgb7IKbxHiS-E7bp_W2ZqhPeqXpZ_Or40Jpjvns";
#[cfg(any(test, debug_assertions))]
const TEST_UNLOCK_LICENSE: &str = "SYMBOLICA_UNLOCK_TEST";

#[cfg(any(test, debug_assertions))]
pub(crate) const TEST_UNLOCK_TOKEN: &str = concat!(
    "eyJsaWNlbnNlIjoiU1lNQk9MSUNBX1VOTE9DS19URVNUIiwicGFja2FnZSI6InB5c2VjZGVjIiwidmVyc2lvbiI6MX0",
    ".",
    "VKUj1gBSnqHBETCWB7UV2ySynCfmPlTZ8RvEx4HR0Nr4w1n-SDHkneMOKFAuKfDmvY14YmW9WwDx7JDCHKKOBQ"
);

/// A failed online check. `revocation` is the server's signed ban of a perpetual key.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug)]
pub(crate) struct Rejection {
    message: String,
    revocation: Option<String>,
}

#[cfg(not(target_arch = "wasm32"))]
impl From<String> for Rejection {
    fn from(message: String) -> Self {
        Self {
            message,
            revocation: None,
        }
    }
}

/// The authenticated binding of a perpetual package key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PerpetualClaims {
    user_id: u64,
    package: String,
    line: signed::Version,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct UnlockClaims {
    pub package: String,
    license: String,
    token_id: String,
    expires_at: u32,
    perpetual: Option<PerpetualClaims>,
}

#[cfg(not(target_arch = "wasm32"))]
static CHECKED_UNLOCK_LICENSES: LazyLock<Mutex<HashMap<(u32, String), Arc<AtomicBool>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

thread_local! {
    static LIBRARY_UNLOCKS: RefCell<Vec<Arc<AtomicBool>>> = const { RefCell::new(Vec::new()) };
}

#[cfg(any(test, debug_assertions))]
fn verify_signature(
    public_key: &str,
    payload: &[u8],
    signature: &Signature,
) -> Result<bool, String> {
    let public_key_bytes: [u8; 32] = BASE64URL_NOPAD
        .decode(public_key.as_bytes())
        .map_err(|_| "Invalid compiled Symbolica library unlock public key".to_owned())?
        .try_into()
        .map_err(|_| "Invalid compiled Symbolica library unlock public key length".to_owned())?;

    Ok(PublicKey::new(public_key_bytes)
        .verify(payload, signature)
        .is_ok())
}

#[cfg(any(test, debug_assertions))]
fn get_usize_claim(claims: &HashMap<String, JsonValue>, name: &str) -> Result<usize, String> {
    let value = claims
        .get(name)
        .and_then(JsonValue::get::<f64>)
        .copied()
        .ok_or_else(|| format!("Library unlock token is missing integer claim '{name}'"))?;

    if !value.is_finite() || value < 1.0 || value.fract() != 0.0 || value > usize::MAX as f64 {
        return Err(format!(
            "Library unlock token has invalid integer claim '{name}'"
        ));
    }

    Ok(value as usize)
}

pub(crate) fn verify_token(token: &str) -> Result<UnlockClaims, String> {
    if token.starts_with("SU-") || token.starts_with("SPU-") {
        return verify_readable_unlock(token, SYMBOLICA_PUBLIC_KEY);
    }
    // Legacy no-expiry keys must be reissued. Keep only development fixtures available
    // in test/debug builds; production issuer signatures are never accepted here.
    #[cfg(not(any(test, debug_assertions)))]
    return Err(OUTDATED_LICENSE_KEY_ERROR.to_owned());
    #[cfg(any(test, debug_assertions))]
    verify_legacy_test_unlock(token)
}

fn verify_readable_unlock(token: &str, public_key: &str) -> Result<UnlockClaims, String> {
    let prefix = if token.starts_with("SPU-") {
        "SPU-"
    } else {
        "SU-"
    };
    let mut fields = token
        .strip_prefix(prefix)
        .ok_or("Invalid library unlock format")?
        .splitn(4, '-');
    let user = fields.next().unwrap();
    let package = fields.next().ok_or("Missing library unlock package")?;
    let term = fields.next().ok_or("Missing library unlock expiration")?;
    let signature_text = fields.next().ok_or("Missing library unlock signature")?;
    let claims = signed::verify_with_key(token, signed::Purpose::Library(package), public_key)?;
    let token_id = signature_text.replace('-', "");
    Ok(UnlockClaims {
        package: package.to_owned(),
        license: format!("{prefix}{user}-{package}-{term}-{token_id}"),
        token_id,
        expires_at: claims.expires_at,
        perpetual: claims.perpetual.map(|line| PerpetualClaims {
            user_id: claims.user_id,
            package: package.to_owned(),
            line,
        }),
    })
}

#[cfg(any(test, debug_assertions))]
fn verify_legacy_test_unlock(token: &str) -> Result<UnlockClaims, String> {
    let (payload, signature_text) = token
        .split_once('.')
        .ok_or_else(|| "Invalid Symbolica library unlock token format".to_owned())?;

    if signature_text.contains('.') {
        return Err("Invalid Symbolica library unlock token format".to_owned());
    }

    let payload_bytes = BASE64URL_NOPAD
        .decode(payload.as_bytes())
        .map_err(|_| "Invalid Symbolica library unlock token payload encoding".to_owned())?;
    let signature_bytes: [u8; 64] = BASE64URL_NOPAD
        .decode(signature_text.as_bytes())
        .map_err(|_| "Invalid Symbolica library unlock token signature encoding".to_owned())?
        .try_into()
        .map_err(|_| "Invalid Symbolica library unlock token signature length".to_owned())?;
    let signature = Signature::new(signature_bytes);
    let signature_is_valid = verify_signature(TEST_UNLOCK_PUBLIC_KEY, &payload_bytes, &signature)?;
    if !signature_is_valid {
        return Err("Invalid Symbolica library unlock token signature".to_owned());
    }

    let payload = std::str::from_utf8(&payload_bytes)
        .map_err(|_| "Symbolica library unlock token payload is not UTF-8".to_owned())?;
    let value: JsonValue = payload
        .parse()
        .map_err(|_| "Invalid Symbolica library unlock token JSON".to_owned())?;
    let claims = value
        .get::<HashMap<String, JsonValue>>()
        .ok_or_else(|| "Symbolica library unlock token payload is not an object".to_owned())?;

    let version = get_usize_claim(claims, "version")?;
    if version != 1 {
        return Err(format!(
            "Unsupported Symbolica library unlock token version {version}"
        ));
    }

    let package = claims
        .get("package")
        .and_then(JsonValue::get::<String>)
        .filter(|package| {
            !package.is_empty()
                && package
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_'))
        })
        .cloned()
        .ok_or_else(|| "Symbolica library unlock token has invalid package claim".to_owned())?;
    let license = claims
        .get("license")
        .and_then(JsonValue::get::<String>)
        .filter(|license| license.starts_with("SYMBOLICA_UNLOCK_") && license.len() > 17)
        .cloned()
        .ok_or_else(|| "Symbolica library unlock token has invalid license claim".to_owned())?;

    Ok(UnlockClaims {
        package,
        license,
        token_id: signature_text.to_owned(),
        expires_at: u32::MAX,
        perpetual: None,
    })
}

pub(crate) fn start_license_check(claims: &UnlockClaims) -> Result<Arc<AtomicBool>, String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        #[cfg(any(test, debug_assertions))]
        if claims.license == TEST_UNLOCK_LICENSE
            && claims.token_id == TEST_UNLOCK_TOKEN.split_once('.').unwrap().1
        {
            return Ok(Arc::new(AtomicBool::new(true)));
        }
        let cache_key = (std::process::id(), claims.token_id.clone());
        if let Some(enabled) = CHECKED_UNLOCK_LICENSES.lock().unwrap().get(&cache_key) {
            return Ok(enabled.clone());
        }
        let enabled = Arc::new(AtomicBool::new(false));
        if let Some(perpetual) = &claims.perpetual {
            LicenseManager::validate_perpetual_registration_at(
                claims.license.clone(),
                perpetual.clone(),
                signed::Version::current(),
                SYMBOLICA_PUBLIC_KEY,
                "library",
                enabled.clone(),
                LicenseManager::request_registration,
            );
        } else {
            LicenseManager::validate_package_registration_at(
                claims.license.clone(),
                claims.expires_at,
                signed::now()?,
                "library",
                enabled.clone(),
                LicenseManager::check_registration,
            );
        }
        // Cache both outcomes: an expired registration must not perform a
        // network lookup on every Python frame or silently gain an unlock.
        CHECKED_UNLOCK_LICENSES
            .lock()
            .unwrap()
            .insert(cache_key, enabled.clone());
        Ok(enabled)
    }
    #[cfg(target_arch = "wasm32")]
    Ok(Arc::new(AtomicBool::new(true)))
}

#[cfg(not(target_arch = "wasm32"))]
fn lock_directory() -> io::Result<(PathBuf, bool)> {
    if let Some(path) = std::env::var_os("SYMBOLICA_LOCK_DIR") {
        return Ok((PathBuf::from(path), false));
    }

    let project_dirs = ProjectDirs::from("io", "symbolica", "symbolica").ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "Could not determine the per-user Symbolica lock directory; set SYMBOLICA_LOCK_DIR",
        )
    })?;
    let base = project_dirs
        .runtime_dir()
        .unwrap_or_else(|| project_dirs.cache_dir());
    Ok((base.join("locks"), true))
}

#[cfg(not(target_arch = "wasm32"))]
fn prepare_lock_directory(path: &Path, repair_permissions: bool) -> io::Result<()> {
    let mut builder = DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path)?;

    let metadata = std::fs::symlink_metadata(path)?;
    if !metadata.file_type().is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Symbolica lock path '{}' is not a directory",
                path.display()
            ),
        ));
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        if metadata.permissions().mode() & 0o077 != 0 {
            if repair_permissions {
                std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))?;
            } else {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!(
                        "SYMBOLICA_LOCK_DIR '{}' must only be accessible by its owner",
                        path.display()
                    ),
                ));
            }
        }
    }

    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn try_acquire_lock_in(directory: &Path, name: &str) -> io::Result<Option<File>> {
    let path = directory.join(name);
    match std::fs::symlink_metadata(&path) {
        Ok(metadata) if !metadata.file_type().is_file() => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Symbolica lock path '{}' is not a regular file",
                    path.display()
                ),
            ));
        }
        Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
        _ => {}
    }

    let mut options = OpenOptions::new();
    options.read(true).write(true).create(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }

    let file = options.open(path)?;
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(error)) => Err(error),
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn try_acquire_lock(name: &str) -> io::Result<Option<File>> {
    let (directory, repair_permissions) = lock_directory()?;
    prepare_lock_directory(&directory, repair_permissions)?;
    try_acquire_lock_in(&directory, name)
}

/// A verified unlock for a Rust library.
///
/// Construct this through [`crate::set_library_key!`], then call [`Self::unlock`] around every
/// synchronous library operation. Library-owned workers can call [`Self::unlock`], or use
/// [`InheritedLibraryUnlock`] to propagate the calling operation's
/// authorization to worker jobs. Symbolica propagates unlocks to its own workers internally.
///
/// # Examples
///
/// ```no_run
/// use std::sync::LazyLock;
/// use symbolica::{license::LibraryUnlock, set_library_key};
///
/// pub(crate) static UNLOCK: LazyLock<LibraryUnlock> = LazyLock::new(|| {
///     set_library_key!("YOUR_KEY").unwrap()
/// });
///
/// fn main() {
///     let _unlock = UNLOCK.unlock();
/// }
/// ```
#[derive(Clone, Debug)]
pub struct LibraryUnlock {
    enabled: Arc<AtomicBool>,
}

impl LibraryUnlock {
    /// Verify a token and bind it to the crate name supplied by [`crate::set_library_key!`].
    #[doc(hidden)]
    pub fn for_crate(token: &str, crate_name: &str) -> Result<Self, String> {
        let claims = verify_token(token)?;
        if claims.package != crate_name {
            return Err(format!(
                "Library unlock token for package '{}' cannot be registered by crate '{}'",
                claims.package, crate_name
            ));
        }
        let enabled = start_license_check(&claims)?;
        Ok(Self { enabled })
    }

    /// Authorize Symbolica calls on the current thread until the returned guard is dropped.
    /// An expired or rejected key without a confirmed online extension returns an inert guard
    /// and does not override the user's normal license or single-core limits.
    #[inline]
    pub fn unlock(&self) -> LibraryUnlockGuard {
        LibraryUnlockGuard::with_license(self.enabled.clone())
    }
}

/// A thread-bound Rust library unlock guard.
///
/// Same-thread callbacks inherit the authorization. The guard is deliberately not `Send`;
/// workers can call [`LibraryUnlock::unlock`] themselves or use
/// [`InheritedLibraryUnlock`] to propagate authorization to their jobs.
#[must_use = "the library is unlocked only while this guard is alive"]
pub struct LibraryUnlockGuard {
    enabled: Arc<AtomicBool>,
    _not_send: PhantomData<Rc<()>>,
}

impl LibraryUnlockGuard {
    #[inline]
    fn with_license(enabled: Arc<AtomicBool>) -> Self {
        LIBRARY_UNLOCKS.with(|licenses| licenses.borrow_mut().push(enabled.clone()));
        Self {
            enabled,
            _not_send: PhantomData,
        }
    }
}

impl Drop for LibraryUnlockGuard {
    #[inline]
    fn drop(&mut self) {
        LIBRARY_UNLOCKS.with(|licenses| {
            let mut licenses = licenses.borrow_mut();
            let index = licenses
                .iter()
                .rposition(|license| Arc::ptr_eq(license, &self.enabled))
                .expect("unbalanced library unlock scope");
            licenses.remove(index);
        });
    }
}

/// Return whether the current Rust thread is inside an enabled library unlock scope.
#[inline]
pub(crate) fn current_thread_is_unlocked() -> bool {
    LIBRARY_UNLOCKS.with(|licenses| {
        licenses
            .borrow()
            .iter()
            .any(|license| license.load(Relaxed))
    })
}

/// A library license captured for workers of the current library operation.
///
/// Capture on the calling thread before dispatching work. For Python callers, the
/// licensed package frame must still be on that thread's stack. Activate the handle
/// on each worker and keep the returned guard alive for that worker's work.
///
/// Libraries must keep both the handle and its activation guards within the licensed
/// operation. Dropping a guard removes its authorization from the worker thread.
///
/// ```
/// use symbolica::license::InheritedLibraryUnlock;
///
/// let unlock = InheritedLibraryUnlock::capture();
/// std::thread::scope(|threads| {
///     threads.spawn(|| {
///         let _guard = unlock.activate();
///         // Call Symbolica here, using the caller's library authorization.
///     });
/// });
/// ```
#[derive(Clone)]
pub struct InheritedLibraryUnlock {
    enabled: Option<Arc<AtomicBool>>,
}

impl InheritedLibraryUnlock {
    /// Inherit one enabled Rust library license, or a licensed Python frame.
    ///
    /// If the selected license's initial background check rejects it, workers lose
    /// the inherited authorization; they do not switch to another library license.
    /// Without inherited authorization, the user's normal license or restricted
    /// execution limits apply.
    #[inline]
    pub fn capture() -> Self {
        let enabled = LIBRARY_UNLOCKS.with(|licenses| {
            licenses
                .borrow()
                .iter()
                .rev()
                .find(|license| license.load(Relaxed))
                .cloned()
        });
        #[cfg(any(feature = "python_api", feature = "python_export"))]
        // An inherited worker already has its license flag. Do not attach to
        // Python there: the calling Python thread may be waiting with the GIL.
        let enabled = enabled.or_else(crate::api::python::library_unlock_frame_license);
        Self { enabled }
    }

    /// Authorize this worker until the returned guard is dropped.
    /// Returns `None` if no enabled library license was captured. A later background
    /// rejection makes existing handles and guards inert.
    #[inline]
    pub fn activate(&self) -> Option<LibraryUnlockGuard> {
        self.enabled
            .as_ref()
            .map(|enabled| LibraryUnlockGuard::with_license(enabled.clone()))
    }
}

#[cfg(test)]
mod unlock_tests {
    use super::*;

    #[test]
    fn readable_unlock_matches_python_issuer_and_authenticates_all_fields() {
        let public_key = "GX9rI-FshTLGq8g4-s1ep4m-DHaykgM0A5v6iz02jWE";
        let token = "SU-123-demo.package-2030.01.01-AZ6EG2XJLXTZU3W5ARCEVV3RDEPM3LFHRNCEMKQ2Z5MZTGJBAHXNNDUC4DGHWLQ4F6SCHMAWEAVO55ZV74DK3ZFOGS4YKHODPLFS4CI";
        let claims = verify_readable_unlock(token, public_key).unwrap();
        assert_eq!(claims.package, "demo.package");
        assert_eq!(claims.license, token);
        assert_eq!(claims.expires_at, 1_893_456_000);
        for (from, to) in [
            ("demo.package", "other.package"),
            ("2030.01.01", "2040.01.01"),
            ("123", "124"),
            ("AZ6EG", "BZ6EG"),
        ] {
            assert!(verify_readable_unlock(&token.replace(from, to), public_key).is_err());
        }
        for invalid in [
            token.to_owned() + "=",
            token.replace("2030.01.01", "2030.02.30"),
            token.replace("SU-", "SO-"),
            token.replace("demo.package", "demo-package"),
        ] {
            assert!(verify_readable_unlock(&invalid, public_key).is_err());
        }
        // Signature grouping has one canonical cache identity.
        let (header, signature) = token.rsplit_once('-').unwrap();
        let grouped = signature
            .as_bytes()
            .chunks(8)
            .map(|c| std::str::from_utf8(c).unwrap())
            .collect::<Vec<_>>()
            .join("-");
        assert_eq!(
            verify_readable_unlock(&format!("{header}-{grouped}"), public_key).unwrap(),
            claims
        );
        assert!(verify_token(token).is_err()); // a development issuer isn't trusted in production
    }

    // Shared with the license server's issuer and operator script tests (seed [42; 32]).
    const TEST_PUBLIC_KEY: &str = "GX9rI-FshTLGq8g4-s1ep4m-DHaykgM0A5v6iz02jWE";
    const PERPETUAL_LIBRARY_TOKEN: &str = "SPU-123-demo.package-v3.1-57ZONBA7FNDK6FDSUI6U6DSL53DV5G3OI7LOEMUBJZUCEBE4QGKHMPPBHE2O5GO6TNAEDLQY4QVB7UNBO4J7HM32G7NABGBNGJJBUDI";
    const PERPETUAL_APPLICATION_TOKEN: &str = "SPO-123-my_crate-v3.1-J246XN5MVO22J6VE6YCOIDG45E2XEJW42XK56TLLH7FIFJT5GGBLFXAE3WAUNP7HPWS2WWLKZHUTXJWHH7VRNYSHBVA223UZU5ONEBY";
    const REVOCATION_123_DEMO_PACKAGE: &str = "BUXEYBG2DA4WPKUEUKIX5AGKJC6RI7HYJS55PKIR5KHJREXNZWVYZXECEJT7QOA4NMJUDPGHPWEG2WB2PXW64WHX73A7HMREG7Y6QCY";

    #[test]
    fn perpetual_unlock_matches_server_issuer_and_has_a_canonical_identity() {
        let claims = verify_readable_unlock(PERPETUAL_LIBRARY_TOKEN, TEST_PUBLIC_KEY).unwrap();
        assert_eq!(claims.package, "demo.package");
        assert_eq!(claims.license, PERPETUAL_LIBRARY_TOKEN);
        assert_eq!(claims.expires_at, 0);
        assert_eq!(
            claims.perpetual,
            Some(PerpetualClaims {
                user_id: 123,
                package: "demo.package".into(),
                line: signed::Version { major: 3, minor: 1 },
            })
        );
        let (header, signature) = PERPETUAL_LIBRARY_TOKEN.rsplit_once('-').unwrap();
        let grouped = signature
            .as_bytes()
            .chunks(8)
            .map(|c| std::str::from_utf8(c).unwrap())
            .collect::<Vec<_>>()
            .join("-");
        assert_eq!(
            verify_readable_unlock(&format!("{header}-{grouped}"), TEST_PUBLIC_KEY).unwrap(),
            claims
        );
        for invalid in [
            PERPETUAL_LIBRARY_TOKEN.replace("v3.1", "v3.2"),
            PERPETUAL_LIBRARY_TOKEN.replace("v3.1", "3.1"),
            PERPETUAL_LIBRARY_TOKEN.replace("v3.1", "v03.1"),
            PERPETUAL_LIBRARY_TOKEN.replace("v3.1", "2030.01.01"),
            PERPETUAL_LIBRARY_TOKEN.replace("demo.package", "other.package"),
            PERPETUAL_LIBRARY_TOKEN.replace("SPU-", "SU-"),
            PERPETUAL_LIBRARY_TOKEN.replace("SPU-", "SPO-"),
        ] {
            assert!(
                verify_readable_unlock(&invalid, TEST_PUBLIC_KEY).is_err(),
                "{invalid}"
            );
        }
        assert!(verify_token(PERPETUAL_LIBRARY_TOKEN).is_err()); // development issuer
        assert!(
            signed::verify_with_key(
                PERPETUAL_APPLICATION_TOKEN,
                signed::Purpose::Library("my_crate"),
                TEST_PUBLIC_KEY
            )
            .is_err()
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn perpetual_keys_work_offline_for_covered_releases_and_need_a_signed_ban() {
        let perpetual = || PerpetualClaims {
            user_id: 123,
            package: "demo.package".into(),
            line: signed::Version { major: 3, minor: 1 },
        };
        let rejection = |message: &str, revocation: Option<&str>| Rejection {
            message: format!("Could not activate\nError: {message}"),
            revocation: revocation.map(str::to_owned),
        };
        for (release, status, revocation, expected) in [
            // Covered releases: enabled immediately; only a valid signed ban disables.
            ("3.1", "ok", None, true),
            ("3.0", "ok", None, true),
            ("3.1", "network", None, true),
            ("3.1", "License revoked: account is inactive", None, true),
            ("3.1", "Unknown license", None, true),
            ("3.1", "License has expired", None, true),
            (
                "3.1",
                "License revoked: account is inactive",
                Some("FORGED"),
                true,
            ),
            (
                "3.1",
                "Too many requests; retry in 5 minutes",
                Some(REVOCATION_123_DEMO_PACKAGE),
                true,
            ),
            (
                "3.1",
                "License revoked: account is inactive",
                Some(REVOCATION_123_DEMO_PACKAGE),
                false,
            ),
            // Newer releases: the subscription is checked synchronously.
            ("3.2", "ok", None, true),
            ("4.0", "ok", None, true),
            (
                "3.2",
                "License expired: the perpetual license covers Symbolica 3.1",
                None,
                false,
            ),
            ("3.2", "network", None, false),
        ] {
            let covered = release.starts_with("3.1") || release.starts_with("3.0");
            let enabled = Arc::new(AtomicBool::new(false));
            let caller = std::thread::current().id();
            let called = Arc::new(AtomicBool::new(false));
            let called_check = called.clone();
            let status = status.to_owned();
            let revocation = revocation.map(str::to_owned);
            let worker = LicenseManager::validate_perpetual_registration_at(
                "authenticated-key".into(),
                perpetual(),
                signed::Version::parse(release).unwrap(),
                TEST_PUBLIC_KEY,
                "library",
                enabled.clone(),
                move |key| {
                    assert_eq!(key, "authenticated-key");
                    assert_eq!(
                        std::thread::current().id() == caller,
                        !covered,
                        "covered releases check in the background, newer ones synchronously"
                    );
                    called_check.store(true, Relaxed);
                    match status.as_str() {
                        "ok" => Ok(()),
                        "network" => Err(NETWORK_ERROR.to_owned().into()),
                        status => Err(rejection(status, revocation.as_deref())),
                    }
                },
            );
            assert_eq!(worker.is_some(), covered);
            if let Some(worker) = worker {
                worker.join().unwrap();
            }
            assert!(called.load(Relaxed));
            assert_eq!(enabled.load(Relaxed), expected, "{release}");
        }
        // A revocation for another account or package does not apply.
        for (user_id, package) in [(124, "demo.package"), (123, "demo")] {
            let enabled = Arc::new(AtomicBool::new(false));
            LicenseManager::validate_perpetual_registration_at(
                "authenticated-key".into(),
                PerpetualClaims {
                    user_id,
                    package: package.into(),
                    line: signed::Version { major: 3, minor: 1 },
                },
                signed::Version { major: 3, minor: 1 },
                TEST_PUBLIC_KEY,
                "library",
                enabled.clone(),
                move |_| {
                    Err(rejection(
                        "License revoked: inactive",
                        Some(REVOCATION_123_DEMO_PACKAGE),
                    ))
                },
            )
            .unwrap()
            .join()
            .unwrap();
            assert!(enabled.load(Relaxed));
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn test_lock_directory(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("symbolica-lock-test-{}-{name}", std::process::id()))
    }

    #[test]
    fn verifies_development_unlock_token() {
        assert_eq!(
            verify_token(TEST_UNLOCK_TOKEN).unwrap(),
            UnlockClaims {
                package: "pysecdec".to_owned(),
                license: TEST_UNLOCK_LICENSE.to_owned(),
                token_id: TEST_UNLOCK_TOKEN.split_once('.').unwrap().1.to_owned(),
                expires_at: u32::MAX,
                perpetual: None,
            }
        );
    }

    #[test]
    fn rejects_noncanonical_unlock_token_encoding() {
        let (payload, signature) = TEST_UNLOCK_TOKEN.split_once('.').unwrap();
        for token in [
            format!("{payload}=.{signature}"),
            format!("{payload}.{signature}="),
            format!("{payload}.{signature}\n"),
            format!("{payload}.{}", signature.replace('-', "+")),
        ] {
            assert!(verify_token(&token).unwrap_err().contains("encoding"));
        }

        // Changing only unused trailing bits must not create an alternate token ID.
        assert!(signature.ends_with('Q'));
        let noncanonical = format!("{payload}.{}R", &signature[..signature.len() - 1]);
        assert!(
            verify_token(&noncanonical)
                .unwrap_err()
                .contains("encoding")
        );
    }

    #[test]
    fn rejects_tampered_unlock_token() {
        let mut token = TEST_UNLOCK_TOKEN.to_owned();
        token.replace_range(..1, "f");
        assert_eq!(
            verify_token(&token).unwrap_err(),
            "Invalid Symbolica library unlock token signature"
        );
    }

    #[test]
    fn rust_guard_is_thread_bound() {
        let registration = LibraryUnlock::for_crate(TEST_UNLOCK_TOKEN, "pysecdec").unwrap();
        assert!(!current_thread_is_unlocked());
        {
            let _guard = registration.unlock();
            assert!(current_thread_is_unlocked());
            assert!(
                !std::thread::spawn(current_thread_is_unlocked)
                    .join()
                    .unwrap()
            );
        }
        assert!(!current_thread_is_unlocked());
    }

    #[test]
    fn rust_guard_is_nested() {
        let registration = LibraryUnlock::for_crate(TEST_UNLOCK_TOKEN, "pysecdec").unwrap();
        let outer = registration.unlock();
        {
            let _inner = registration.unlock();
            assert!(current_thread_is_unlocked());
        }
        assert!(current_thread_is_unlocked());
        drop(outer);
        assert!(!current_thread_is_unlocked());
    }

    #[test]
    fn symbolica_worker_can_inherit_unlock() {
        let registration = LibraryUnlock::for_crate(TEST_UNLOCK_TOKEN, "pysecdec").unwrap();
        let _guard = registration.unlock();
        let inherited = InheritedLibraryUnlock::capture();
        assert!(
            std::thread::spawn(move || {
                assert!(!current_thread_is_unlocked());
                let enabled = {
                    let _guard = inherited.activate();
                    current_thread_is_unlocked()
                };
                assert!(!current_thread_is_unlocked());
                enabled
            })
            .join()
            .unwrap()
        );
    }

    #[test]
    fn inherited_unlock_does_not_create_authorization() {
        let disabled = LibraryUnlock {
            enabled: Arc::new(AtomicBool::new(false)),
        };
        let _guard = disabled.unlock();
        let inherited = InheritedLibraryUnlock::capture();
        assert!(inherited.enabled.is_none());
        assert!(
            !std::thread::spawn(move || {
                let _guard = inherited.activate();
                current_thread_is_unlocked()
            })
            .join()
            .unwrap()
        );
    }

    #[test]
    fn inherited_unlock_is_removed_before_reusing_rayon_workers() {
        use rayon::prelude::*;

        let registration = LibraryUnlock {
            enabled: Arc::new(AtomicBool::new(true)),
        };
        let _guard = registration.unlock();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let inherited = InheritedLibraryUnlock::capture();
        pool.install(|| {
            assert!((0..64).into_par_iter().all(|_| {
                let enabled = {
                    let _guard = inherited.activate();
                    current_thread_is_unlocked()
                };
                assert!(!current_thread_is_unlocked());
                enabled
            }));
        });
        pool.broadcast(|_| assert!(!current_thread_is_unlocked()));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn inherited_unlock_tracks_background_rejection_in_active_worker() {
        let registration = LibraryUnlock {
            enabled: Arc::new(AtomicBool::new(false)),
        };
        let (reject_tx, reject_rx) = std::sync::mpsc::channel();
        let check = LicenseManager::validate_package_registration_at(
            "test-library-key".to_owned(),
            1,
            0,
            "library",
            registration.enabled.clone(),
            move |_| {
                reject_rx.recv().unwrap();
                Err("License revoked".to_owned())
            },
        )
        .unwrap();
        let _guard = registration.unlock();
        let inherited = InheritedLibraryUnlock::capture();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let (revoked_tx, revoked_rx) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let _guard = inherited.activate();
            assert!(current_thread_is_unlocked());
            ready_tx.send(()).unwrap();
            revoked_rx.recv().unwrap();
            assert!(!current_thread_is_unlocked());
        });
        ready_rx.recv().unwrap();
        reject_tx.send(()).unwrap();
        check.join().unwrap();
        revoked_tx.send(()).unwrap();
        worker.join().unwrap();
    }

    #[test]
    fn nested_inherited_unlock_preserves_selected_license() {
        let registration = LibraryUnlock {
            enabled: Arc::new(AtomicBool::new(true)),
        };
        let _guard = registration.unlock();
        let outer = InheritedLibraryUnlock::capture();
        std::thread::scope(|threads| {
            threads
                .spawn(|| {
                    let _guard = outer.activate();
                    let inner = InheritedLibraryUnlock::capture();
                    std::thread::scope(|children| {
                        children
                            .spawn(|| {
                                {
                                    let _guard = inner.activate();
                                    assert!(current_thread_is_unlocked());
                                    registration.enabled.store(false, Relaxed);
                                    assert!(!current_thread_is_unlocked());
                                }
                                assert!(!current_thread_is_unlocked());
                            })
                            .join()
                            .unwrap();
                    });
                })
                .join()
                .unwrap();
        });
    }

    #[test]
    fn inherited_unlock_selects_one_enabled_license() {
        let first = LibraryUnlock {
            enabled: Arc::new(AtomicBool::new(true)),
        };
        let second = LibraryUnlock {
            enabled: Arc::new(AtomicBool::new(true)),
        };
        let disabled = LibraryUnlock {
            enabled: Arc::new(AtomicBool::new(false)),
        };
        let _first = first.unlock();
        let _second = second.unlock();
        let _disabled = disabled.unlock();
        let inherited = InheritedLibraryUnlock::capture();
        std::thread::scope(|threads| {
            threads
                .spawn(|| {
                    {
                        let _guard = inherited.activate();
                        assert!(current_thread_is_unlocked());
                        second.enabled.store(false, Relaxed);
                        // The worker keeps the selected license, even though
                        // the caller still has another enabled license.
                        assert!(!current_thread_is_unlocked());
                    }
                    LIBRARY_UNLOCKS.with(|licenses| assert!(licenses.borrow().is_empty()));
                })
                .join()
                .unwrap();
        });
        assert!(current_thread_is_unlocked());
    }

    #[test]
    fn inherited_unlock_cleans_up_after_panic() {
        let registration = LibraryUnlock {
            enabled: Arc::new(AtomicBool::new(true)),
        };
        let guard = registration.unlock();
        let inherited = InheritedLibraryUnlock::capture();
        std::thread::spawn(move || {
            let panic = std::panic::catch_unwind(|| {
                let _guard = inherited.activate();
                assert!(current_thread_is_unlocked());
                panic!("job panic");
            });
            assert!(panic.is_err());
            assert!(!current_thread_is_unlocked());
        })
        .join()
        .unwrap();
        assert!(current_thread_is_unlocked());
        drop(guard);
        assert!(!current_thread_is_unlocked());
    }

    #[test]
    fn parallel_symbolica_callback_inherits_unlock() {
        use crate::atom::AtomCore;

        let registration = LibraryUnlock::for_crate(TEST_UNLOCK_TOKEN, "pysecdec").unwrap();
        let _guard = registration.unlock();
        let expression = crate::parse!("a+b+c+d+e+f+g+h");

        let result = expression.map_terms(
            |term| {
                assert!(current_thread_is_unlocked());
                term.to_owned()
            },
            4,
        );
        assert_eq!(result, expression);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn second_restricted_thread_panics_without_running() {
        let directory = test_lock_directory("restricted-thread");
        let other_directory = test_lock_directory("restricted-thread-other");
        for d in [&directory, &other_directory] {
            let _ = std::fs::remove_dir_all(d);
            prepare_lock_directory(d, true).unwrap();
        }

        // The permit is per user, so use private lock directories in a separate process.
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "license::unlock_tests::second_restricted_thread_child",
                "--ignored",
                "--nocapture",
            ])
            .env("SYMBOLICA_LOCK_DIR", &directory)
            .env("SYMBOLICA_TEST_OTHER_LOCK_DIR", &other_directory)
            .env_remove("SYMBOLICA_LICENSE")
            .env("SYMBOLICA_HIDE_BANNER", "1")
            .output()
            .unwrap();
        for d in [&directory, &other_directory] {
            std::fs::remove_dir_all(d).unwrap();
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success()
                && stdout.contains("second_restricted_thread_child ... ok"),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "run in a child process by second_restricted_thread_panics_without_running"]
    fn second_restricted_thread_child() {
        let other_directory = std::env::var_os("SYMBOLICA_TEST_OTHER_LOCK_DIR").unwrap();

        // Run restricted without contacting the license server.
        assert!(
            LICENSE_MANAGER
                .set(LicenseManager { has_license: false })
                .is_ok()
        );
        let holds_permit = || RESTRICTED_THREAD_PERMIT.with(|permit| permit.borrow().is_some());

        // Take the permit without initializing the global state.
        let _ = crate::state::Workspace::get_local();
        assert!(holds_permit());

        // Another lock directory does not give a second thread of this process a permit.
        unsafe { std::env::set_var("SYMBOLICA_LOCK_DIR", other_directory) };

        std::thread::spawn(move || {
            // Catching the panic does not let the thread in: every retry panics again. The
            // first attempt would also initialize the global state.
            for _ in 0..2 {
                let error = std::panic::catch_unwind(|| crate::symbol!("z")).unwrap_err();
                assert_eq!(
                    error.downcast_ref::<String>().map(String::as_str),
                    Some(RESTRICTED_THREAD_WARNING)
                );
                assert!(std::panic::catch_unwind(|| crate::parse!("a+b")).is_err());
                assert!(!holds_permit());
            }
        })
        .join()
        .unwrap();

        // The global state was not poisoned, so the first thread can continue.
        let z = crate::symbol!("z");
        assert_eq!(crate::parse!("z+1"), crate::atom::Atom::var(z) + 1);
        assert!(holds_permit());

        // A built-in function with its own notation, which is not printed yet.
        let tan = crate::parse!("tan(y)");
        let latex = || {
            use crate::atom::AtomCore;
            format!("{}", tan.printer(crate::printer::PrintOptions::latex()))
        };
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    // Building the notation table looks up symbols, which panics. That
                    // must not poison the table for the thread that holds the permit.
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(latex));
                    assert!(result.is_err());
                })
                .join()
                .unwrap();
        });
        assert!(latex().contains("\\tan"), "{}", latex());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn private_per_user_lock_excludes_other_handles() {
        let directory = test_lock_directory("exclusive");
        let _ = std::fs::remove_dir_all(&directory);
        prepare_lock_directory(&directory, true).unwrap();

        let first = try_acquire_lock_in(&directory, "test.lock")
            .unwrap()
            .unwrap();
        assert!(
            try_acquire_lock_in(&directory, "test.lock")
                .unwrap()
                .is_none()
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            assert_eq!(
                std::fs::metadata(&directory).unwrap().permissions().mode() & 0o077,
                0
            );
            assert_eq!(
                std::fs::metadata(directory.join("test.lock"))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o077,
                0
            );
        }

        drop(first);
        assert!(
            try_acquire_lock_in(&directory, "test.lock")
                .unwrap()
                .is_some()
        );
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn explicit_lock_directory_must_be_private() {
        use std::os::unix::fs::PermissionsExt;

        let directory = test_lock_directory("permissions");
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir(&directory).unwrap();
        std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o755)).unwrap();

        let error = prepare_lock_directory(&directory, false).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
        std::fs::remove_dir(directory).unwrap();
    }
}

mod signed {
    //! Issuer-signed offline, application and library licenses. See docs/signed-licenses.md.

    use data_encoding::{BASE32_NOPAD, BASE64URL_NOPAD};
    use ed25519_compact::{PublicKey, Signature};
    use std::time::{SystemTime, UNIX_EPOCH};

    const PREFIX: &str = "SL1.";
    const DOMAIN: &[u8] = b"Symbolica license v1\0";
    const HEADER_LEN: usize = 13;
    const SIGNATURE_LEN: usize = 64;
    const ENCODED_SIGNATURE_LEN: usize = 103;
    // Allow an optional separator between each pair of Base32 characters.
    const MAX_SIGNATURE_TEXT_LEN: usize = ENCODED_SIGNATURE_LEN * 2 - 1;
    const MAX_CRATE_LEN: usize = 255;
    // A dated `YYYY.MM.DD` or a perpetual `v65535.65535` field.
    const MAX_TERM_LEN: usize = 12;
    const APPLICATION: u8 = 2;
    const LIBRARY: u8 = 3;
    const PERPETUAL_APPLICATION: u8 = 4;
    const PERPETUAL_LIBRARY: u8 = 5;
    const REVOCATION: u8 = 6;

    /// A Symbolica `MAJOR.MINOR` release line. A perpetual key covers its line,
    /// including all patch releases, and every earlier release.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    pub(crate) struct Version {
        pub major: u16,
        pub minor: u16,
    }

    impl Version {
        /// Canonical `MAJOR.MINOR` without leading zeros; the major version is at least 1.
        pub(crate) fn parse(text: &str) -> Option<Self> {
            let number = |s: &str| {
                (!s.is_empty()
                    && s.len() <= 5
                    && s.bytes().all(|b| b.is_ascii_digit())
                    && (s == "0" || !s.starts_with('0')))
                .then(|| s.parse::<u16>().ok())
                .flatten()
            };
            let (major, minor) = text.split_once('.')?;
            let version = Self {
                major: number(major)?,
                minor: number(minor)?,
            };
            (version.major > 0).then_some(version)
        }

        /// The release line of a package version such as `3.1.2` or `3.2.0-rc.1`.
        /// Pre-release and build suffixes are ignored.
        pub(crate) fn release(version: &str) -> Option<Self> {
            let release = version.split(['-', '+']).next()?;
            let parts: Vec<_> = release.split('.').collect();
            if !(2..=3).contains(&parts.len())
                || parts
                    .iter()
                    .any(|p| p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()))
            {
                return None;
            }
            Some(Self {
                major: parts[0].parse().ok()?,
                minor: parts[1].parse().ok()?,
            })
        }

        /// The release line of this Symbolica build.
        pub(crate) fn current() -> Self {
            Self::release(env!("CARGO_PKG_VERSION")).expect("Symbolica has a MAJOR.MINOR version")
        }

        pub(crate) fn covers(self, release: Self) -> bool {
            release <= self
        }

        fn encode(self) -> u32 {
            u32::from(self.major) << 16 | u32::from(self.minor)
        }

        fn decode(field: u32) -> Option<Self> {
            let version = Self {
                major: (field >> 16) as u16,
                minor: field as u16,
            };
            (version.major > 0).then_some(version)
        }
    }

    impl std::fmt::Display for Version {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "{}.{}", self.major, self.minor)
        }
    }

    #[derive(Clone, Copy)]
    pub(crate) enum Purpose<'a> {
        Offline,
        Application(&'a str),
        Library(&'a str),
    }

    #[derive(Debug, PartialEq, Eq)]
    pub(crate) struct Claims {
        pub user_id: u64,
        /// Exclusive offline expiry. Zero (always expired) for perpetual keys, so
        /// code unaware of `perpetual` falls back to an online subscription check.
        pub expires_at: u32,
        /// The release line covered forever by an `SPO-`/`SPU-` key.
        pub perpetual: Option<Version>,
    }

    pub(crate) fn verify(token: &str, purpose: Purpose<'_>) -> Result<Claims, String> {
        verify_with_key(token, purpose, super::SYMBOLICA_PUBLIC_KEY)
    }

    pub(super) fn now() -> Result<u64, String> {
        Ok(SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| "System clock is before the Unix epoch".to_owned())?
            .as_secs())
    }

    // Offline dates represent exclusive expiration at midnight UTC. The bounded year
    // range fits the existing unsigned 32-bit timestamp used in the signed payload.
    pub(super) fn parse_expiration(date: &str) -> Result<u32, String> {
        let invalid = || {
            "Invalid offline expiration date: expected YYYY.MM.DD within the supported timestamp range".to_owned()
        };
        let bytes = date.as_bytes();
        if bytes.len() != 10
            || bytes[4] != b'.'
            || bytes[7] != b'.'
            || !bytes
                .iter()
                .enumerate()
                .all(|(i, b)| i == 4 || i == 7 || b.is_ascii_digit())
        {
            return Err(invalid());
        }
        let year: u32 = date[..4].parse().map_err(|_| invalid())?;
        let month: usize = date[5..7].parse().map_err(|_| invalid())?;
        let day: u32 = date[8..].parse().map_err(|_| invalid())?;
        if !(1970..=2106).contains(&year) || !(1..=12).contains(&month) {
            return Err(invalid());
        }
        let leap = |year: u32| {
            year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400))
        };
        let months = [
            31,
            if leap(year) { 29 } else { 28 },
            31,
            30,
            31,
            30,
            31,
            31,
            30,
            31,
            30,
            31,
        ];
        if day == 0 || day > months[month - 1] {
            return Err(invalid());
        }
        let days = (1970..year)
            .map(|y| if leap(y) { 366 } else { 365 })
            .sum::<u32>()
            + months[..month - 1].iter().sum::<u32>()
            + day
            - 1;
        days.checked_mul(86400)
            .filter(|seconds| *seconds > 0)
            .ok_or_else(invalid)
    }

    pub(super) fn decode_offline_signature(signature: &str) -> Result<Vec<u8>, String> {
        if signature.len() > MAX_SIGNATURE_TEXT_LEN || signature.split('-').any(str::is_empty) {
            return Err("Invalid offline signature length or grouping".to_owned());
        }
        let encoded: Vec<_> = signature.bytes().filter(|&b| b != b'-').collect();
        if encoded.len() != ENCODED_SIGNATURE_LEN {
            return Err("Invalid offline signature length".to_owned());
        }
        let decoded = BASE32_NOPAD
            .decode(&encoded)
            .map_err(|_| "Invalid signed Symbolica license encoding")?;
        if decoded.len() != SIGNATURE_LEN {
            return Err("Invalid signed Symbolica license signature length".to_owned());
        }
        Ok(decoded)
    }

    fn decode_offline(token: &str) -> Result<Vec<u8>, String> {
        if token.starts_with("SYMBOLICA2-")
            || (token.starts_with("SL") && !token.starts_with(PREFIX))
        {
            return Err(super::OUTDATED_LICENSE_KEY_ERROR.to_owned());
        }
        // 20 decimal digits suffice for any u64 user ID.
        if token.len() > 2 + 20 + 1 + 10 + 1 + MAX_SIGNATURE_TEXT_LEN {
            return Err("Signed Symbolica license is too long".to_owned());
        }
        let encoded = token
            .strip_prefix("S-")
            .ok_or("Invalid signed Symbolica offline license format")?;
        // Keep the grouped signature intact after splitting the user ID and date.
        let mut fields = encoded.splitn(3, '-');
        let user = fields.next().unwrap();
        let date = fields.next().ok_or("Missing offline expiration date")?;
        let signature = fields.next().ok_or("Missing offline license signature")?;
        if user.is_empty() || user.starts_with('0') || !user.bytes().all(|b| b.is_ascii_digit()) {
            return Err("Invalid offline license user ID".to_owned());
        }
        let user_id: u64 = user
            .parse()
            .map_err(|_| "Invalid offline license user ID")?;
        let expires_at = parse_expiration(date)?;
        let signature = decode_offline_signature(signature)?;
        let mut bytes = Vec::with_capacity(HEADER_LEN + SIGNATURE_LEN);
        bytes.push(1);
        bytes.extend_from_slice(&expires_at.to_be_bytes());
        bytes.extend_from_slice(&user_id.to_be_bytes());
        bytes.extend_from_slice(&signature);
        Ok(bytes)
    }

    fn decode_package(token: &str, prefix: &str, purpose: u8) -> Result<Vec<u8>, String> {
        if token.len()
            > prefix.len() + 20 + 1 + MAX_CRATE_LEN + 1 + MAX_TERM_LEN + 1 + MAX_SIGNATURE_TEXT_LEN
        {
            return Err("Signed Symbolica license is too long".to_owned());
        }
        let mut fields = token
            .strip_prefix(prefix)
            .ok_or("Invalid package license format")?
            .splitn(4, '-');
        let user = fields.next().unwrap();
        let package = fields.next().ok_or("Missing license package")?;
        let term = fields.next().ok_or("Missing license expiration date")?;
        let signature = fields.next().ok_or("Missing license signature")?;
        let perpetual = matches!(purpose, PERPETUAL_APPLICATION | PERPETUAL_LIBRARY);
        // Reuse the offline parser for canonical IDs, dates and signature grouping.
        // A perpetual key stores its release line in the same 32-bit field.
        let date = if perpetual { "1970.01.02" } else { term };
        let mut bytes = decode_offline(&format!("S-{user}-{date}-{signature}"))?;
        if perpetual {
            let version = term
                .strip_prefix('v')
                .and_then(Version::parse)
                .ok_or("Invalid perpetual license version: expected vMAJOR.MINOR")?;
            bytes[1..5].copy_from_slice(&version.encode().to_be_bytes());
        }
        bytes[0] = purpose;
        bytes.splice(HEADER_LEN..HEADER_LEN, package.bytes());
        Ok(bytes)
    }

    /// Whether `revocation` is Symbolica's signed ban of every perpetual key of
    /// this account and package. Unsigned server rejections never disable one.
    pub(super) fn verify_revocation_with_key(
        user_id: u64,
        package: &str,
        revocation: &str,
        public_key: &str,
    ) -> bool {
        let Ok(signature) = BASE32_NOPAD.decode(revocation.as_bytes()) else {
            return false;
        };
        let (Ok(signature), Ok(key)) = (
            Signature::from_slice(&signature),
            BASE64URL_NOPAD.decode(public_key.as_bytes()),
        ) else {
            return false;
        };
        let Ok(key) = <[u8; 32]>::try_from(key) else {
            return false;
        };
        let mut message = DOMAIN.to_vec();
        message.push(REVOCATION);
        message.extend_from_slice(&user_id.to_be_bytes());
        message.extend_from_slice(package.as_bytes());
        revocation.len() == ENCODED_SIGNATURE_LEN
            && PublicKey::new(key).verify(&message, &signature).is_ok()
    }

    pub(super) fn verify_with_key(
        token: &str,
        purpose: Purpose<'_>,
        public_key: &str,
    ) -> Result<Claims, String> {
        let bytes = match purpose {
            Purpose::Offline => decode_offline(token)?,
            Purpose::Application(_) if token.starts_with("SO-") => {
                decode_package(token, "SO-", APPLICATION)?
            }
            Purpose::Application(_) if token.starts_with("SPO-") => {
                decode_package(token, "SPO-", PERPETUAL_APPLICATION)?
            }
            Purpose::Library(_) if token.starts_with("SPU-") => {
                decode_package(token, "SPU-", PERPETUAL_LIBRARY)?
            }
            Purpose::Library(_) => decode_package(token, "SU-", LIBRARY)?,
            Purpose::Application(_) => {
                let encoded = token
                    .strip_prefix(PREFIX)
                    .ok_or(super::OUTDATED_LICENSE_KEY_ERROR)?;
                if encoded.len() > (HEADER_LEN + MAX_CRATE_LEN + SIGNATURE_LEN).div_ceil(3) * 4 {
                    return Err("Signed Symbolica license is too long".to_owned());
                }
                BASE64URL_NOPAD
                    .decode(encoded.as_bytes())
                    .map_err(|_| "Invalid signed Symbolica license encoding")?
            }
        };
        if bytes.len() < HEADER_LEN + SIGNATURE_LEN {
            return Err("Signed Symbolica license is truncated".to_owned());
        }
        let (payload, signature) = bytes.split_at(bytes.len() - SIGNATURE_LEN);
        let key: [u8; 32] = BASE64URL_NOPAD
            .decode(public_key.as_bytes())
            .map_err(|_| "Invalid compiled Symbolica public key")?
            .try_into()
            .map_err(|_| "Invalid compiled Symbolica public key length")?;
        let signature = Signature::from_slice(signature)
            .map_err(|_| "Invalid signed Symbolica license signature length")?;
        let mut message = Vec::with_capacity(DOMAIN.len() + payload.len());
        message.extend_from_slice(DOMAIN);
        message.extend_from_slice(payload);
        PublicKey::new(key)
            .verify(&message, &signature)
            .map_err(|_| "Invalid signed Symbolica license signature")?;

        match purpose {
            Purpose::Offline if payload[0] == 1 && payload.len() == HEADER_LEN => {}
            Purpose::Application(crate_name) | Purpose::Library(crate_name)
                if if matches!(purpose, Purpose::Application(_)) {
                    matches!(payload[0], APPLICATION | PERPETUAL_APPLICATION)
                } else {
                    matches!(payload[0], LIBRARY | PERPETUAL_LIBRARY)
                } =>
            {
                let package = &payload[HEADER_LEN..];
                if package.is_empty()
                    || package.len() > MAX_CRATE_LEN
                    || !package.iter().all(|c| {
                        c.is_ascii_alphanumeric()
                            || *c == b'_'
                            || (*c == b'.' && matches!(purpose, Purpose::Library(_)))
                    })
                    || package != crate_name.as_bytes()
                {
                    return Err(
                        "Package license does not match the calling crate or package".to_owned(),
                    );
                }
            }
            _ => {
                return Err(
                    "Signed Symbolica license has the wrong purpose or payload length".to_owned(),
                );
            }
        }
        // Fixed-width fields are read only after checking the minimum length and signature.
        let field = u32::from_be_bytes(payload[1..5].try_into().unwrap());
        let user_id = u64::from_be_bytes(payload[5..13].try_into().unwrap());
        if user_id == 0 || field == 0 {
            return Err("Signed Symbolica license has an invalid user ID or expiration".to_owned());
        }
        if matches!(payload[0], PERPETUAL_APPLICATION | PERPETUAL_LIBRARY) {
            let version = Version::decode(field)
                .ok_or("Signed Symbolica license has an invalid perpetual version")?;
            return Ok(Claims {
                user_id,
                expires_at: 0,
                perpetual: Some(version),
            });
        }
        Ok(Claims {
            user_id,
            expires_at: field,
            perpetual: None,
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ed25519_compact::{KeyPair, Seed};

        fn issuer() -> KeyPair {
            KeyPair::from_seed(Seed::new([42; 32]))
        }

        #[test]
        fn readable_application_matches_python_issuer_and_accepts_authenticated_expiry() {
            let key = BASE64URL_NOPAD.encode(issuer().pk.as_ref());
            let token = "SO-123-my_crate-2030.01.01-AKUMMZKLK45MRQRCLWWYWSTJIPZPSKJCAB4PBVGUDGCUV7LRHSNCKLDORADRIGSHQNJLLNSRZYG7G3VOPLG5CDA2QWU2MA2GQ66UUCI";
            let claims = verify_with_key(token, Purpose::Application("my_crate"), &key).unwrap();
            assert_eq!(
                claims,
                Claims {
                    user_id: 123,
                    expires_at: 1_893_456_000,
                    perpetual: None,
                }
            );
            assert!(verify_with_key(token, Purpose::Offline, &key).is_err());
            assert!(verify_with_key(token, Purpose::Application("other_crate"), &key).is_err());
            for (from, to) in [
                ("123", "124"),
                ("2030.01.01", "2040.01.01"),
                ("my_crate", "other_crate"),
                ("AKUMM", "BKUMM"),
            ] {
                assert!(
                    verify_with_key(
                        &token.replace(from, to),
                        Purpose::Application("my_crate"),
                        &key
                    )
                    .is_err()
                );
            }
            // An authenticated expired offline key must reach the renewal decision.
            let expired = sign_offline(123, "2000.01.01");
            let claims = verify_with_key(&expired, Purpose::Offline, &key).unwrap();
            assert_eq!(claims.expires_at, 946_684_800);
            #[cfg(not(target_arch = "wasm32"))]
            super::super::LicenseManager::validate_signed_registration_at(
                expired.clone(),
                claims.expires_at,
                946_684_800,
                move |received| {
                    assert_eq!(received, expired);
                    Ok(())
                },
            )
            .unwrap();
        }

        #[test]
        fn all_readable_purposes_are_distinct_and_allow_online_renewal() {
            let key = BASE64URL_NOPAD.encode(issuer().pk.as_ref());
            for (kind, prefix, purpose, package) in [
                (1, "S-123", Purpose::Offline, ""),
                (2, "SO-123-demo", Purpose::Application("demo"), "demo"),
                (3, "SU-123-demo", Purpose::Library("demo"), "demo"),
            ] {
                let p = payload(kind, parse_expiration("2000.01.01").unwrap(), 123, package);
                let mut message = DOMAIN.to_vec();
                message.extend_from_slice(&p);
                let signature = BASE32_NOPAD.encode(issuer().sk.sign(message, None).as_ref());
                let token = format!("{prefix}-2000.01.01-{signature}");
                let claims = verify_with_key(&token, purpose, &key).unwrap();
                assert_eq!(claims.user_id, 123);
                for replacement in ["S-123", "SO-123-demo", "SU-123-demo"] {
                    if replacement != prefix {
                        let changed = token.replacen(prefix, replacement, 1);
                        let other = if replacement.starts_with("SO-") {
                            Purpose::Application("demo")
                        } else if replacement.starts_with("SU-") {
                            Purpose::Library("demo")
                        } else {
                            Purpose::Offline
                        };
                        assert!(verify_with_key(&changed, other, &key).is_err());
                    }
                }
                #[cfg(not(target_arch = "wasm32"))]
                for extended in [true, false] {
                    let expected = token.clone();
                    let result = super::super::LicenseManager::validate_signed_registration_at(
                        token.clone(),
                        claims.expires_at,
                        u64::from(claims.expires_at),
                        move |received| {
                            assert_eq!(received, expected);
                            if extended {
                                Ok(())
                            } else {
                                Err("subscription expired".to_owned())
                            }
                        },
                    );
                    assert_eq!(result.is_ok(), extended);
                }
            }
        }

        #[test]
        fn release_lines_are_canonical_and_compare_numerically() {
            let v = |s| Version::parse(s);
            assert_eq!(v("3.1"), Some(Version { major: 3, minor: 1 }));
            for bad in [
                "", "3", "3.", ".1", "03.1", "3.01", "0.1", "3.1.0", "v3.1", "65536.0",
            ] {
                assert_eq!(v(bad), None, "{bad}");
            }
            let r = |s| Version::release(s);
            assert_eq!(r("3.1.7"), v("3.1"));
            assert_eq!(r("3.2.0-rc.1"), v("3.2"));
            assert_eq!(r("3.1.0+build"), v("3.1"));
            for bad in ["", "3", "3.1.0.1", "x3.1.0", "3..0"] {
                assert_eq!(r(bad), None, "{bad}");
            }
            assert_eq!(Version::current(), r(env!("CARGO_PKG_VERSION")).unwrap());
            let line = v("3.1").unwrap();
            assert!(line.covers(v("3.1").unwrap()) && line.covers(v("3.0").unwrap()));
            assert!(line.covers(v("2.9").unwrap()));
            assert!(!line.covers(v("3.2").unwrap()) && !line.covers(v("4.0").unwrap()));
            assert!(v("3.10").unwrap().covers(v("3.9").unwrap()));
            assert!(!v("3.9").unwrap().covers(v("3.10").unwrap()));
            assert_eq!(v("3.10").unwrap().to_string(), "3.10");
        }

        #[test]
        fn perpetual_keys_never_verify_as_dated_keys_or_another_purpose() {
            let key = BASE64URL_NOPAD.encode(issuer().pk.as_ref());
            let line = Version { major: 3, minor: 1 };
            for (kind, prefix, purpose, other) in [
                (
                    4,
                    "SPO",
                    Purpose::Application("demo"),
                    Purpose::Library("demo"),
                ),
                (
                    5,
                    "SPU",
                    Purpose::Library("demo"),
                    Purpose::Application("demo"),
                ),
            ] {
                let p = payload(kind, line.encode(), 123, "demo");
                let token = format!("{prefix}-123-demo-v3.1-{}", group_signature(&sign_raw(&p)));
                assert_eq!(
                    verify_with_key(&token, purpose, &key).unwrap(),
                    Claims {
                        user_id: 123,
                        expires_at: 0,
                        perpetual: Some(line),
                    }
                );
                assert!(verify_with_key(&token, other, &key).is_err());
                assert!(verify_with_key(&token, Purpose::Offline, &key).is_err());
                // The dated prefix with the same signature reinterprets the field as a date.
                let dated = token.replacen(prefix, &prefix.replace('P', ""), 1);
                assert!(verify_with_key(&dated, purpose, &key).is_err());
                // A dated signature cannot be presented as perpetual.
                let dated_signature = sign_raw(&payload(kind - 2, line.encode(), 123, "demo"));
                let forged = format!(
                    "{prefix}-123-demo-v3.1-{}",
                    group_signature(&dated_signature)
                );
                assert!(verify_with_key(&forged, purpose, &key).is_err());
                for version in ["v0.1", "v3.1.0", "v", "3.1", "v3.01"] {
                    let changed = token.replacen("v3.1", version, 1);
                    assert!(
                        verify_with_key(&changed, purpose, &key).is_err(),
                        "{version}"
                    );
                }
            }
            // The longest perpetual key fits the token bound.
            let package = "x".repeat(MAX_CRATE_LEN);
            let max = Version {
                major: 65535,
                minor: 65535,
            };
            let p = payload(PERPETUAL_LIBRARY, max.encode(), u64::MAX, &package);
            let signature = BASE32_NOPAD
                .encode(&sign_raw(&p))
                .chars()
                .map(String::from)
                .collect::<Vec<_>>()
                .join("-");
            let token = format!("SPU-{}-{package}-v65535.65535-{signature}", u64::MAX);
            assert_eq!(token.len(), 499);
            assert_eq!(
                verify_with_key(&token, Purpose::Library(&package), &key)
                    .unwrap()
                    .perpetual,
                Some(max)
            );
        }

        #[test]
        fn revocations_are_bound_to_account_and_package() {
            let key = BASE64URL_NOPAD.encode(issuer().pk.as_ref());
            let revocation = "BUXEYBG2DA4WPKUEUKIX5AGKJC6RI7HYJS55PKIR5KHJREXNZWVYZXECEJT7QOA4NMJUDPGHPWEG2WB2PXW64WHX73A7HMREG7Y6QCY";
            assert!(verify_revocation_with_key(
                123,
                "demo.package",
                revocation,
                &key
            ));
            assert!(!verify_revocation_with_key(
                124,
                "demo.package",
                revocation,
                &key
            ));
            assert!(!verify_revocation_with_key(123, "demo", revocation, &key));
            assert!(!verify_revocation_with_key(
                123,
                "demo.package",
                revocation,
                super::super::SYMBOLICA_PUBLIC_KEY
            ));
            for invalid in [
                "",
                "AAAA",
                &revocation.to_lowercase(),
                &format!("{revocation}A"),
            ] {
                assert!(!verify_revocation_with_key(
                    123,
                    "demo.package",
                    invalid,
                    &key
                ));
            }
            // A key signature (purpose 5) is not a revocation.
            let p = payload(
                PERPETUAL_LIBRARY,
                Version { major: 3, minor: 1 }.encode(),
                123,
                "demo.package",
            );
            let signature = BASE32_NOPAD.encode(&sign_raw(&p));
            assert!(!verify_revocation_with_key(
                123,
                "demo.package",
                &signature,
                &key
            ));
        }

        fn sign_raw(payload: &[u8]) -> Vec<u8> {
            let mut message = DOMAIN.to_vec();
            message.extend_from_slice(payload);
            issuer().sk.sign(message, None).as_ref().to_vec()
        }

        fn payload(kind: u8, expires: u32, user: u64, package: &str) -> Vec<u8> {
            let mut payload = vec![kind];
            payload.extend_from_slice(&expires.to_be_bytes());
            payload.extend_from_slice(&user.to_be_bytes());
            payload.extend_from_slice(package.as_bytes());
            payload
        }

        fn sign(payload: &[u8]) -> String {
            let mut message = DOMAIN.to_vec();
            message.extend_from_slice(payload);
            let mut bytes = payload.to_vec();
            bytes.extend_from_slice(issuer().sk.sign(message, None).as_ref());
            format!("{PREFIX}{}", BASE64URL_NOPAD.encode(&bytes))
        }

        fn group_signature(signature: &[u8]) -> String {
            let encoded = BASE32_NOPAD.encode(signature);
            encoded
                .as_bytes()
                .chunks(8)
                .map(|group| std::str::from_utf8(group).unwrap())
                .collect::<Vec<_>>()
                .join("-")
        }

        fn sign_offline(user: u64, date: &str) -> String {
            let p = payload(1, parse_expiration(date).unwrap(), user, "");
            let mut message = DOMAIN.to_vec();
            message.extend_from_slice(&p);
            format!(
                "S-{user}-{date}-{}",
                BASE32_NOPAD.encode(issuer().sk.sign(message, None).as_ref())
            )
        }

        fn check(token: &str, purpose: Purpose<'_>, now: u64) -> Result<Claims, String> {
            let claims = verify_with_key(
                token,
                purpose,
                &BASE64URL_NOPAD.encode(issuer().pk.as_ref()),
            )?;
            if now >= u64::from(claims.expires_at) {
                return Err("expired".to_owned());
            }
            Ok(claims)
        }

        #[test]
        fn readable_offline_round_trip_and_expiration_boundary() {
            let token = sign_offline(u64::MAX, "2030.01.01");
            // Shared with the Python issuer test: catches serialization and signing drift.
            assert_eq!(
                token,
                "S-18446744073709551615-2030.01.01-GAOSLAUT2OILZPBWRLPQNFWSKVU2FBE2PK6RKPXSL3RKZ6CXPT6RV2EG6A7ZJ7Y7O4XKQQPJLBCPHSUM6EI5EA27GIUTYXE2QZUEKCI"
            );
            assert_eq!(token.len(), 137);
            for user in [1, 123, 1_000_000_000, u64::MAX] {
                let token = sign_offline(user, "2030.01.01");
                assert_eq!(
                    check(&token, Purpose::Offline, 1_893_455_999).unwrap(),
                    Claims {
                        user_id: user,
                        expires_at: 1_893_456_000,
                        perpetual: None,
                    }
                );
            }
            for now in [1_893_456_000, 1_893_456_001, u64::MAX] {
                assert!(
                    check(&token, Purpose::Offline, now)
                        .unwrap_err()
                        .contains("expired")
                );
            }
            assert!(check(&token, Purpose::Application("my_crate"), 0).is_err());
            assert!(
                verify(&token, Purpose::Offline)
                    .unwrap_err()
                    .contains("signature")
            );
        }

        #[test]
        fn readable_offline_fields_and_signature_are_authenticated() {
            let token = sign_offline(123, "2030.01.01");
            assert_eq!(token.len(), 120);
            let signature = token.strip_prefix("S-123-2030.01.01-").unwrap();
            assert!(!signature.contains('-'));
            for changed in [
                token.replace("S-123-", "S-124-"),
                token.replace("2030.01.01", "2030.01.02"),
            ] {
                assert!(
                    check(&changed, Purpose::Offline, 0)
                        .unwrap_err()
                        .contains("signature")
                );
            }
            let bytes = decode_offline_signature(signature).unwrap();
            for i in 0..bytes.len() {
                let mut changed = bytes.clone();
                changed[i] ^= 1;
                let token = format!("S-123-2030.01.01-{}", group_signature(&changed));
                assert!(
                    check(&token, Purpose::Offline, 0).is_err(),
                    "signature byte {i}"
                );
            }
        }

        #[test]
        fn uppercase_base32_accepts_optional_signature_grouping() {
            let bytes = [0xfb; SIGNATURE_LEN];
            let grouped = group_signature(&bytes);
            assert!(
                grouped
                    .bytes()
                    .all(|b| b.is_ascii_uppercase() || matches!(b, b'2'..=b'7' | b'-'))
            );
            assert!(!grouped.contains("--"));
            assert_eq!(decode_offline_signature(&grouped).unwrap(), bytes);
            assert_eq!(
                decode_offline_signature(&BASE32_NOPAD.encode(&bytes)).unwrap(),
                bytes
            );
            for index in (8..grouped.len()).step_by(9) {
                for separator in [".", "_", " ", "--"] {
                    let mut bad = grouped.clone();
                    bad.replace_range(index..index + 1, separator);
                    assert!(
                        decode_offline_signature(&bad).is_err(),
                        "separator {index}: {separator:?}"
                    );
                }
            }
            for invalid in ["a", "0", "1", "8", "9", "_", "=", "-"] {
                let mut bad = grouped.clone();
                bad.replace_range(..1, invalid);
                assert!(decode_offline_signature(&bad).is_err(), "symbol {invalid}");
            }
            assert!(decode_offline_signature(&grouped.to_ascii_lowercase()).is_err());
            // Canonical unpadded Base32 requires the final three unused bits to be zero.
            let mut noncanonical = group_signature(&[0; SIGNATURE_LEN]);
            noncanonical.pop();
            noncanonical.push('B');
            assert!(decode_offline_signature(&noncanonical).is_err());
            for group_len in [1, 4, 8, 16, ENCODED_SIGNATURE_LEN] {
                let valid = sign_offline(u64::MAX, "2030.01.01");
                let (header, signature) = valid.rsplit_once('-').unwrap();
                let grouped = signature
                    .as_bytes()
                    .chunks(group_len)
                    .map(|group| std::str::from_utf8(group).unwrap())
                    .collect::<Vec<_>>()
                    .join("-");
                assert!(check(&format!("{header}-{grouped}"), Purpose::Offline, 0).is_ok());
            }
            for bad in [format!("-{grouped}"), format!("{grouped}-")] {
                assert!(decode_offline_signature(&bad).is_err());
            }
            let valid = sign_offline(123, "2030.01.01");
            assert!(check(&valid.replacen("S-", "S", 1), Purpose::Offline, 0).is_err());
            assert!(check(&valid.replace('-', ""), Purpose::Offline, 0).is_err());
        }

        #[test]
        fn offline_dates_follow_the_utc_calendar() {
            for (date, seconds) in [
                ("1970.01.02", 86400),
                ("2000.02.29", 951782400),
                ("2024.02.29", 1709164800),
                ("2030.01.01", 1893456000),
                ("2100.03.01", 4107542400),
                ("2106.02.07", 4294944000),
            ] {
                assert_eq!(parse_expiration(date).unwrap(), seconds, "{date}");
            }
            for date in [
                "1970.01.01",
                "1969.12.31",
                "2106.02.08",
                "9999.01.01",
                "2023.02.29",
                "2100.02.29",
                "2030.04.31",
                "2030.00.01",
                "2030.13.01",
                "2030.01.00",
                "2030.1.01",
                "2030-01-01",
                "abcd.ef.gh",
                "2030.01.é",
            ] {
                assert!(parse_expiration(date).is_err(), "{date}");
            }
        }

        #[test]
        fn readable_offline_rejects_malformed_fields() {
            let valid = sign_offline(123, "2030.01.01");
            for user in [
                "",
                "0",
                "0123",
                "+123",
                "-123",
                "18446744073709551616",
                "１２３",
                "1 23",
            ] {
                assert!(
                    check(
                        &valid.replace("S-123-", &format!("S-{user}-")),
                        Purpose::Offline,
                        0
                    )
                    .is_err(),
                    "{user}"
                );
            }
            for token in [
                "S-123",
                "S-123-2030.01.01",
                "S-123-2030.01.01-",
                "SYMBOLICA2-123-2030.01.01-AAAA",
                "S-123-2030.01.01-AAAA",
            ] {
                assert!(check(token, Purpose::Offline, 0).is_err());
            }
            assert!(check(&(valid.clone() + "="), Purpose::Offline, 0).is_err());
            assert!(check(&(valid + "\n"), Purpose::Offline, 0).is_err());
            // Binary SL1 tokens remain reserved for application activation.
            assert!(check(&sign(&payload(1, 1893456000, 123, "")), Purpose::Offline, 0).is_err());
        }

        #[test]
        fn application_is_bound_to_purpose_and_exact_crate() {
            let token = sign(&payload(2, 100, 1, "my_crate"));
            assert!(check(&token, Purpose::Application("my_crate"), 99).is_ok());
            assert!(check(&token, Purpose::Application("other_crate"), 99).is_err());
            assert!(check(&token, Purpose::Offline, 99).is_err());
            assert!(check(&token, Purpose::Application("my_crate"), 100).is_err());
            assert!(
                check(
                    &sign(&payload(1, 100, 1, "")),
                    Purpose::Application("my_crate"),
                    99
                )
                .is_err()
            );
        }

        #[test]
        fn every_payload_and_signature_byte_is_authenticated() {
            let token = sign(&payload(2, 100, 1, "my_crate"));
            let original = BASE64URL_NOPAD
                .decode(token[PREFIX.len()..].as_bytes())
                .unwrap();
            for i in 0..original.len() {
                let mut bytes = original.clone();
                bytes[i] ^= 1;
                let changed = format!("{PREFIX}{}", BASE64URL_NOPAD.encode(&bytes));
                assert!(
                    check(&changed, Purpose::Application("my_crate"), 99).is_err(),
                    "byte {i}"
                );
            }
            // A test issuer is never trusted by the production entry point, even in debug builds.
            assert!(
                verify(&token, Purpose::Application("my_crate"))
                    .unwrap_err()
                    .contains("signature")
            );
        }

        #[test]
        fn rejects_malformed_and_invalid_signed_claims() {
            for token in ["", "SL2.AAAA", "SL1.====", "SL1.a.b", "SL1.AAAA"] {
                assert!(check(token, Purpose::Offline, 0).is_err());
            }
            assert!(check(&format!("SL1.{}", "A".repeat(1000)), Purpose::Offline, 0).is_err());
            for p in [
                payload(0, 100, 1, ""),
                payload(1, 100, 0, ""),
                payload(1, 100, 1, "extra"),
                payload(1, 0, 1, ""),
            ] {
                assert!(check(&sign(&p), Purpose::Offline, 0).is_err());
            }
            for package in ["", "bad-crate", "x.y"] {
                assert!(
                    check(
                        &sign(&payload(2, 100, 1, package)),
                        Purpose::Application(package),
                        0
                    )
                    .is_err()
                );
            }
            // Library unlock signatures use another message format and cannot authorize licenses.
            let p = payload(1, 100, 1, "");
            let mut bytes = p.clone();
            bytes.extend_from_slice(issuer().sk.sign(p, None).as_ref());
            assert!(
                check(
                    &format!("SL1.{}", BASE64URL_NOPAD.encode(&bytes)),
                    Purpose::Offline,
                    0
                )
                .is_err()
            );
        }
    }
}
