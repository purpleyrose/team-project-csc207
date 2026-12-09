package data_access;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import entities.GutenbergBook;
import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.http.HttpClient;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import use_case.gutenberg_import.GutenbergTextCleaner;

/** All tests are local: no Gutendex or gutenberg.org network calls. */
class GutendexDownloadDataAccessObjectTest {
    private HttpServer server;
    private GutendexDownloadDataAccessObject dao;
    private String baseUrl;

    @BeforeEach
    void setUp() throws IOException {
        server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        baseUrl = "http://127.0.0.1:" + server.getAddress().getPort();

        server.createContext("/utf8", exchange -> reply(exchange, 200,
                "text/plain; charset=utf-8", "A line of text.\nAn em dash — and café.\n"
                        .getBytes(StandardCharsets.UTF_8)));
        server.createContext("/bom", exchange -> reply(exchange, 200,
                "text/plain; charset=utf-8",
                "\uFEFFFirst line\nSecond line".getBytes(StandardCharsets.UTF_8)));
        server.createContext("/latin1", exchange -> reply(exchange, 200,
                "text/plain; charset=iso-8859-1", "café".getBytes(StandardCharsets.ISO_8859_1)));
        server.createContext("/latin1-noheader", exchange -> reply(exchange, 200,
                null, "café".getBytes(StandardCharsets.ISO_8859_1)));
        server.createContext("/missing-header", exchange -> reply(exchange, 200,
                null, "Some UTF-8 text — okay".getBytes(StandardCharsets.UTF_8)));
        server.createContext("/unavailable", exchange -> reply(exchange, 503,
                "text/plain", "Service Unavailable".getBytes(StandardCharsets.UTF_8)));
        server.createContext("/empty", exchange -> reply(exchange, 200,
                "text/plain", "   \n".getBytes(StandardCharsets.UTF_8)));
        server.createContext("/html", exchange -> reply(exchange, 200,
                "text/html", "<!DOCTYPE html><html>Unavailable</html>"
                        .getBytes(StandardCharsets.UTF_8)));
        server.createContext("/redirect", exchange -> {
            exchange.getResponseHeaders().set("Location", baseUrl + "/utf8");
            exchange.sendResponseHeaders(302, -1);
            exchange.close();
        });
        server.createContext("/gutenberg", exchange -> reply(exchange, 200,
                "text/plain; charset=utf-8", ("Project Gutenberg notices\n"
                        + "*** START OF THE PROJECT GUTENBERG EBOOK THE EXAMPLE ***\n"
                        + "Chapter I\nActual text.\n"
                        + "*** END OF THE PROJECT GUTENBERG EBOOK THE EXAMPLE ***\n"
                        + "Licence text").getBytes(StandardCharsets.UTF_8)));
        server.start();
        dao = new GutendexDownloadDataAccessObject(HttpClient.newBuilder()
                .followRedirects(HttpClient.Redirect.NORMAL).build());
    }

    @AfterEach
    void tearDown() {
        server.stop(0);
    }

    private static void reply(HttpExchange exchange, int status, String contentType,
                              byte[] body) throws IOException {
        if (contentType != null) {
            exchange.getResponseHeaders().set("Content-Type", contentType);
        }
        exchange.sendResponseHeaders(status, body.length);
        try (OutputStream output = exchange.getResponseBody()) {
            output.write(body);
        }
    }

    private GutenbergBook book(Map<String, String> formats) {
        return new GutenbergBook(1513, "Romeo and Juliet", List.of("Shakespeare, William"),
                formats);
    }

    @Test
    void downloadsRawTextAndPreservesLineBreaks() {
        String text = dao.downloadPlainText(
                book(Map.of("text/plain; charset=utf-8", baseUrl + "/utf8")));
        assertEquals("A line of text.\nAn em dash — and café.\n", text);
    }

    @Test
    void stripsUtf8BomWithoutRemovingOtherContent() {
        String text = dao.downloadPlainText(book(Map.of("text/plain", baseUrl + "/bom")));
        assertEquals("First line\nSecond line", text);
    }

    @Test
    void decodesCharsetFromHttpHeader() {
        String text = dao.downloadPlainText(
                book(Map.of("text/plain; charset=utf-8", baseUrl + "/latin1")));
        assertEquals("café", text);
    }

    @Test
    void fallsBackToCharsetDeclaredInGutendexFormat() {
        String text = dao.downloadPlainText(book(
                Map.of("text/plain; charset=iso-8859-1", baseUrl + "/latin1-noheader")));
        assertEquals("café", text);
    }

    @Test
    void rejectsAnUnknownDeclaredCharset() {
        assertThrows(IllegalStateException.class,
                () -> dao.downloadPlainText(book(Map.of(
                        "text/plain; charset=not-a-real-charset", baseUrl + "/latin1-noheader"))));
    }

    @Test
    void defaultsToUtf8WhenNoCharsetIsSpecified() {
        String text = dao.downloadPlainText(
                book(Map.of("text/plain", baseUrl + "/missing-header")));
        assertEquals("Some UTF-8 text — okay", text);
    }

    @Test
    void prioritizesUtf8WhenSeveralTextFormatsExist() {
        GutenbergBook book = book(Map.of(
                "text/plain; charset=us-ascii", baseUrl + "/unavailable",
                "text/plain; charset=utf-8", baseUrl + "/utf8",
                "text/html", baseUrl + "/html"));
        assertTrue(dao.downloadPlainText(book).contains("café"));
    }

    @Test
    void triesSecondSuppliedPlainTextUrlWhenFirstFails() {
        GutenbergBook book = book(Map.of(
                "text/plain; charset=utf-8", baseUrl + "/unavailable",
                "text/plain", baseUrl + "/utf8"));
        assertTrue(dao.downloadPlainText(book).contains("A line of text."));
    }

    @Test
    void followsRedirectsWhenClientAllowsIt() {
        assertTrue(dao.downloadPlainText(book(Map.of("text/plain", baseUrl + "/redirect")))
                .contains("café"));
    }

    @Test
    void reportsHttp503WithoutReturningAnErrorPage() {
        IllegalStateException error = assertThrows(IllegalStateException.class,
                () -> dao.downloadPlainText(book(Map.of("text/plain", baseUrl + "/unavailable"))));
        assertTrue(error.getMessage().contains("503"));
    }

    @Test
    void rejectsBooksWithoutPlainTextEditions() {
        IllegalStateException error = assertThrows(IllegalStateException.class,
                () -> dao.downloadPlainText(book(Map.of("text/html", baseUrl + "/html"))));
        assertTrue(error.getMessage().contains("No plain-text"));
    }

    @Test
    void rejectsEmptyDownloads() {
        assertThrows(IllegalStateException.class,
                () -> dao.downloadPlainText(book(Map.of("text/plain", baseUrl + "/empty"))));
    }

    @Test
    void rejectsHtmlReturnedAsSuccessfulPlainTextDownload() {
        assertThrows(IllegalStateException.class,
                () -> dao.downloadPlainText(book(Map.of("text/plain", baseUrl + "/html"))));
    }

    @Test
    void rejectsNonHttpDownloadUrls() {
        assertThrows(IllegalStateException.class,
                () -> dao.downloadPlainText(book(Map.of("text/plain", "file:///tmp/book.txt"))));
    }

    @Test
    void rejectsNullBook() {
        assertThrows(IllegalArgumentException.class, () -> dao.downloadPlainText(null));
    }

    @Test
    void existingCleanerRemovesGutenbergMarkersAfterDownload() {
        String raw = dao.downloadPlainText(book(Map.of("text/plain", baseUrl + "/gutenberg")));
        assertTrue(raw.contains("Project Gutenberg notices"));
        String cleaned = GutenbergTextCleaner.clean(raw);
        assertEquals("Chapter I\nActual text.", cleaned);
        assertFalse(cleaned.contains("Licence text"));
    }
}
