// Exercise the real HTTP client through a synthetic loopback proxy. The
// fixture never forwards requests and uses only synthetic credentials.
#include "http.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define REQUIRE(x) do {                                                         \
    if (!(x)) {                                                                 \
        std::fprintf(stderr, "%s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #x); \
        std::abort();                                                           \
    }                                                                           \
} while (0)

static void set_env(const char * name, const std::string & value = "") {
#ifdef _WIN32
    REQUIRE(_putenv_s(name, value.c_str()) == 0);
#else
    REQUIRE(value.empty() ? unsetenv(name) == 0 : setenv(name, value.c_str(), 1) == 0);
#endif
}

static void clear_proxy_env() {
    for (const auto * name : { "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "NO_PROXY", "no_proxy" }) {
        set_env(name);
    }
}

struct captured_request {
    std::string method;
    std::string target;
    std::string proxy_auth;
    std::string origin_auth;
};

class proxy_fixture {
public:
    proxy_fixture() {
        server.set_pre_routing_handler([&](const httplib::Request & req, httplib::Response & res) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                requests.push_back({req.method, req.target, req.get_header_value("Proxy-Authorization"),
                                    req.get_header_value("Authorization")});
            }
            if (req.method == "CONNECT") {
                // Inspect the plaintext proxy hop without making a real tunnel.
                res.status = 502;
            } else {
                res.set_content("fixture", "text/plain");
            }
            return httplib::Server::HandlerResponse::Handled;
        });
        port = server.bind_to_any_port("127.0.0.1");
        REQUIRE(port > 0);
        thread = std::thread([&] { server.listen_after_bind(); });
        server.wait_until_ready();
    }

    ~proxy_fixture() {
        server.stop();
        thread.join();
    }

    std::string proxy_url(const std::string & scheme) const {
        return scheme + "://fixture:fake@127.0.0.1:" + std::to_string(port);
    }

    std::string origin_url(const std::string & scheme, const std::string & host = "proxy-test.invalid") const {
        return scheme + "://" + host + ":" + std::to_string(port) + "/fixture";
    }

    std::vector<captured_request> snapshot() {
        std::lock_guard<std::mutex> lock(mutex);
        return requests;
    }

    int port;

private:
    httplib::Server server;
    std::thread thread;
    std::mutex mutex;
    std::vector<captured_request> requests;
};

// Even a direct fallback must stay on the loopback fixture, not use DNS.
static void request_fixture(const std::string & url, bool expect_ok) {
    auto [cli, parts] = common_http_client(url);
    cli.set_direct_hostname_addr_map({{parts.host, "127.0.0.1"}});
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(2, 0);
    cli.set_write_timeout(2, 0);
    cli.set_bearer_token_auth("synthetic-origin-token");
    auto res = cli.Get(parts.path);
    if (expect_ok) {
        REQUIRE(res && res->status == 200 && res->body == "fixture");
    } else {
        REQUIRE(!res || res->status != 200);
    }
}

static void require_last(proxy_fixture & fixture, const std::string & method, const std::string & target,
                         bool proxied) {
    auto requests = fixture.snapshot();
    REQUIRE(!requests.empty());
    const auto & req = requests.back();
    REQUIRE(req.method == method && req.target == target);
    // Base64 of the synthetic username/password fixture:fake.
    REQUIRE(req.proxy_auth == (proxied ? "Basic Zml4dHVyZTpmYWtl" : ""));
    REQUIRE(req.origin_auth == (method == "CONNECT" ? "" : "Bearer synthetic-origin-token"));
}

static bool reject_https_proxy(proxy_fixture & fixture, const char * variable, const std::string & proxy,
                               const std::string & target_scheme) {
    clear_proxy_env();
    set_env(variable, proxy);
    size_t before = fixture.snapshot().size();
    bool rejected = false;
    try {
        request_fixture(fixture.origin_url(target_scheme), target_scheme == "http");
    } catch (const std::runtime_error & e) {
        rejected = std::string(e.what()).find("HTTPS proxy URLs are not supported") != std::string::npos;
        // Rejection must not include the proxy URL or its credentials.
        REQUIRE(std::string(e.what()).find("fixture:fake") == std::string::npos);
    }
    auto after = fixture.snapshot();
    if (!rejected || after.size() != before) {
        std::fprintf(stderr, "Expected HTTPS proxy rejection before any connection (%s target, %zu observed requests)\n",
                     target_scheme.c_str(), after.size() - before);
        if (after.size() > before) {
            std::fprintf(stderr, "Observed plaintext %s; proxy authentication header present: %s\n",
                         after.back().method.c_str(), after.back().proxy_auth.empty() ? "no" : "yes");
        }
        return false;
    }
    return true;
}

int main() {
    proxy_fixture fixture;
    clear_proxy_env();

    // The transport selected by the target scheme and proxy environment is preserved.
    set_env("HTTP_PROXY", fixture.proxy_url("http"));
#ifndef _WIN32
    set_env("http_proxy", fixture.proxy_url("https")); // uppercase takes precedence
#endif
    request_fixture(fixture.origin_url("http"), true);
    require_last(fixture, "GET", fixture.origin_url("http"), true);

    clear_proxy_env();
    set_env("http_proxy", fixture.proxy_url("http"));
    request_fixture(fixture.origin_url("http"), true);
    require_last(fixture, "GET", fixture.origin_url("http"), true);

#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
    clear_proxy_env();
    set_env("HTTP_PROXY", fixture.proxy_url("https")); // wrong target scheme; ignored
    set_env("HTTPS_PROXY", fixture.proxy_url("http"));
    request_fixture(fixture.origin_url("https"), false);
    require_last(fixture, "CONNECT", "proxy-test.invalid:" + std::to_string(fixture.port), true);
#endif

    // Existing malformed scheme-less configuration falls back to a direct request.
    clear_proxy_env();
    set_env("HTTP_PROXY", "127.0.0.1:" + std::to_string(fixture.port));
    request_fixture(fixture.origin_url("http"), true);
    require_last(fixture, "GET", "/fixture", false);

    // Bypassed destinations never select the proxy, even if its scheme is unsupported.
    clear_proxy_env();
    set_env("HTTP_PROXY", fixture.proxy_url("https"));
    set_env("NO_PROXY", "proxy-test.invalid");
    request_fixture(fixture.origin_url("http"), true);
    require_last(fixture, "GET", "/fixture", false);
    set_env("NO_PROXY");
    request_fixture(fixture.origin_url("http", "127.0.0.1"), true);
    require_last(fixture, "GET", "/fixture", false);

    // Run all rejection cases before asserting, so the pre-fix failure records
    // both HTTP and HTTPS destination behavior without touching the network.
    bool ok = true;
    ok &= reject_https_proxy(fixture, "HTTP_PROXY", fixture.proxy_url("https"), "http");
    ok &= reject_https_proxy(fixture, "http_proxy", fixture.proxy_url("HTTPS"), "http");
    ok &= reject_https_proxy(fixture, "HTTP_PROXY", "  " + fixture.proxy_url("https"), "http");
    ok &= reject_https_proxy(fixture, "HTTP_PROXY", "https://fixture:fake@127.0.0.1:invalid", "http");
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
    ok &= reject_https_proxy(fixture, "HTTPS_PROXY", fixture.proxy_url("https"), "https");
#endif
    clear_proxy_env();
    REQUIRE(ok);
    common_log_flush(common_log_main());
    std::puts("test-http-proxy-config: all transport checks OK");
    return 0;
}
