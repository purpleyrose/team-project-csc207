package data_access;

import entities.GutenbergBook;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.Charset;
import java.nio.charset.IllegalCharsetNameException;
import java.nio.charset.StandardCharsets;
import java.nio.charset.UnsupportedCharsetException;
import java.time.Duration;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import use_case.gutenberg_import.DownloadDataAccessInterface;

/**
 * Real HTTP data-access implementation for obtaining Gutenberg plain-text books.
 * The Gutendex search DAO supplies download URLs through GutenbergBook.getFormats().
 * Header/footer removal is deliberately left to GutenbergTextCleaner in the use case.
 */
public final class GutendexDownloadDataAccessObject implements DownloadDataAccessInterface {
    private static final Duration REQUEST_TIMEOUT = Duration.ofSeconds(30);

    private final HttpClient client;

    /** Production constructor. Redirects are followed for Gutenberg mirrors/CDN hosts. */
    public GutendexDownloadDataAccessObject() {
        this(HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(10))
                .followRedirects(HttpClient.Redirect.NORMAL)
                .build());
    }

    /** Allow a local HTTP server or a replacement HttpClient in tests. */
    public GutendexDownloadDataAccessObject(HttpClient client) {
        this.client = Objects.requireNonNull(client, "client");
    }

    /**
     * Downloads the raw text of a selected Gutenberg book. If Gutendex supplies
     * several plain-text URLs, tries the next URL when one is unavailable.
     * No URL is invented from a book ID.
     */
    @Override
    public String downloadPlainText(GutenbergBook book) {
        if (book == null) {
            throw new IllegalArgumentException("Book cannot be null");
        }

        List<Map.Entry<String, String>> candidates = book.getFormats().entrySet().stream()
                .filter(entry -> entry.getKey().toLowerCase(Locale.ROOT).startsWith("text/plain"))
                .filter(entry -> !entry.getValue().isBlank())
                .sorted(Comparator
                        .comparingInt(GutendexDownloadDataAccessObject::formatPriority)
                        .thenComparing(Map.Entry::getKey))
                .toList();

        if (candidates.isEmpty()) {
            throw new IllegalStateException(
                    "No plain-text edition available for: " + book.getTitle());
        }

        IllegalStateException firstFailure = null;
        for (Map.Entry<String, String> candidate : candidates) {
            try {
                return download(candidate.getKey(), candidate.getValue());
            } catch (IllegalStateException failure) {
                // A cancelled/interrupting thread should not start another HTTP request.
                if (Thread.currentThread().isInterrupted()) {
                    throw failure;
                }
                if (firstFailure == null) {
                    firstFailure = failure;
                } else {
                    firstFailure.addSuppressed(failure);
                }
            }
        }
        throw new IllegalStateException(
                "Could not download plain text for: " + book.getTitle()
                        + ". " + firstFailure.getMessage(), firstFailure);
    }

    private String download(String formatKey, String url) {
        URI uri;
        try {
            uri = URI.create(url);
        } catch (IllegalArgumentException exception) {
            throw new IllegalStateException("Invalid Gutenberg download URL: " + url, exception);
        }
        String scheme = uri.getScheme();
        if (scheme == null || uri.getHost() == null
                || !(scheme.equalsIgnoreCase("https") || scheme.equalsIgnoreCase("http"))) {
            throw new IllegalStateException("Gutenberg download URL must use HTTP(S): " + url);
        }

        HttpRequest request = HttpRequest.newBuilder(uri)
                .timeout(REQUEST_TIMEOUT)
                .header("Accept", "text/plain, */*;q=0.1")
                .header("User-Agent", "TextGenerationStudio/0.1 (student project)")
                .GET()
                .build();

        try {
            // Read raw bytes, so we can respect the charset declared by Gutenberg.
            HttpResponse<byte[]> response = client.send(
                    request, HttpResponse.BodyHandlers.ofByteArray());
            if (response.statusCode() != 200) {
                throw new IllegalStateException("Gutenberg download returned HTTP "
                        + response.statusCode() + " from " + uri.getHost());
            }

            Charset charset = resolveCharset(
                    response.headers().firstValue("Content-Type").orElse(""), formatKey);
            String text = new String(response.body(), charset);
            // A UTF-8 BOM is not part of the literary text.
            if (text.startsWith("\uFEFF")) {
                text = text.substring(1);
            }
            if (text.isBlank()) {
                throw new IllegalStateException(
                        "Gutenberg returned an empty book from " + uri.getHost());
            }
            String beginning = text.stripLeading().toLowerCase(Locale.ROOT);
            if (beginning.startsWith("<!doctype html") || beginning.startsWith("<html")) {
                throw new IllegalStateException(
                        "Gutenberg returned an HTML page instead of plain text");
            }
            return text;
        } catch (InterruptedException exception) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("Gutenberg download was interrupted", exception);
        } catch (IOException exception) {
            throw new IllegalStateException(
                    "Could not contact Gutenberg at " + uri.getHost(), exception);
        }
    }

    private static int formatPriority(Map.Entry<String, String> entry) {
        String charset = charsetParameter(entry.getKey());
        if (charset != null && charset.equalsIgnoreCase("utf-8")) {
            return 0;
        }
        return charset == null ? 2 : 1;
    }

    /** Prefer an explicit HTTP charset, then the Gutendex format key, then UTF-8. */
    private static Charset resolveCharset(String contentType, String formatKey) {
        String declared = charsetParameter(contentType);
        if (declared == null) {
            declared = charsetParameter(formatKey);
        }
        if (declared == null) {
            return StandardCharsets.UTF_8;
        }
        try {
            return Charset.forName(declared);
        } catch (IllegalCharsetNameException | UnsupportedCharsetException exception) {
            throw new IllegalStateException(
                    "Unsupported Gutenberg text charset: " + declared, exception);
        }
    }

    private static String charsetParameter(String mediaType) {
        for (String parameter : mediaType.split(";")) {
            String[] parts = parameter.trim().split("=", 2);
            if (parts.length == 2 && parts[0].trim().equalsIgnoreCase("charset")) {
                String value = parts[1].trim();
                if (value.length() >= 2 && value.startsWith("\"") && value.endsWith("\"")) {
                    value = value.substring(1, value.length() - 1);
                }
                return value;
            }
        }
        return null;
    }
}
