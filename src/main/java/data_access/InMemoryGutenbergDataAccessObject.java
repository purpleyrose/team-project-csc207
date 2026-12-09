package data_access;

import entities.GutenbergBook;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import use_case.gutenberg_import.DownloadDataAccessInterface;
import use_case.gutenberg_search.SearchDataAccessInterface;

/**
 * An offline substitute for the real Gutenberg search AND download DAOs.
 * No HTTP, JSON parsing or external downloads are required.
 * The fake catalogue uses invented IDs and fictional sample text.
 */
public final class InMemoryGutenbergDataAccessObject
        implements SearchDataAccessInterface, DownloadDataAccessInterface {

    private static final int PAGE_SIZE = 32;
    private final List<BookRecord> catalogue = createCatalogue();
    private final Map<Integer, BookRecord> booksById = indexById(catalogue);

    @Override
    public List<GutenbergBook> searchBooks(String query, Integer authorYearStart,
                                          Integer authorYearEnd, boolean bySubject) {
        if (authorYearStart != null && authorYearEnd != null
                && authorYearStart > authorYearEnd) {
            throw new IllegalArgumentException("Start year must not exceed end year");
        }
        String search = query == null ? "" : query.trim().toLowerCase(Locale.ROOT);
        List<GutenbergBook> results = new ArrayList<>();
        for (BookRecord record : catalogue) {
            // Gutendex author-year filters include authors alive in the year interval.
            boolean yearsMatch = (authorYearStart == null || record.deathYear >= authorYearStart)
                    && (authorYearEnd == null || record.birthYear <= authorYearEnd);
            if (yearsMatch && matchesQuery(record, search, bySubject)) {
                results.add(record.book);
                if (results.size() == PAGE_SIZE) {
                    break;
                }
            }
        }
        return List.copyOf(results);
    }

    @Override
    public String downloadPlainText(GutenbergBook book) {
        if (book == null) {
            throw new IllegalArgumentException("Book cannot be null");
        }
        BookRecord record = booksById.get(book.getId());
        if (record == null) {
            throw new IllegalArgumentException("Unknown fake Gutenberg book ID: " + book.getId());
        }
        if (record.resourcePath == null) {
            throw new IllegalStateException("No plain-text edition available for: "
                    + record.book.getTitle());
        }
        // Read a bundled resource, not the fake URL shown in the book metadata.
        try (InputStream stream = InMemoryGutenbergDataAccessObject.class
                .getResourceAsStream(record.resourcePath)) {
            if (stream == null) {
                throw new IllegalStateException(
                        "Missing sample text resource: " + record.resourcePath);
            }
            return new String(stream.readAllBytes(), StandardCharsets.UTF_8);
        } catch (IOException exception) {
            throw new IllegalStateException(
                    "Could not read sample book: " + record.book.getTitle(), exception);
        }
    }

    private static boolean matchesQuery(BookRecord record, String search, boolean bySubject) {
        if (search.isEmpty()) {
            return true;
        }
        if (bySubject) {
            String subjects = String.join(" ", record.subjects).toLowerCase(Locale.ROOT);
            for (String word : search.split("\\s+")) {
                if (!subjects.contains(word)) {
                    return false;
                }
            }
            return true;
        }
        String searchable = (record.book.getTitle() + " "
                + String.join(" ", record.book.getAuthors())).toLowerCase(Locale.ROOT);
        for (String word : search.split("\\s+")) {
            if (!searchable.contains(word)) {
                return false;
            }
        }
        return true;
    }

    private static Map<Integer, BookRecord> indexById(List<BookRecord> records) {
        Map<Integer, BookRecord> index = new HashMap<>();
        for (BookRecord record : records) {
            index.put(record.book.getId(), record);
        }
        return Map.copyOf(index);
    }

    private static List<BookRecord> createCatalogue() {
        return List.of(
                record(900001, "Romeo and Juliet", "Shakespeare, William", 1564, 1616,
                        List.of("Drama", "Tragedy", "Romance"), true),
                record(900002, "Hamlet", "Shakespeare, William", 1564, 1616,
                        List.of("Drama", "Tragedy"), true),
                record(900003, "Macbeth", "Shakespeare, William", 1564, 1616,
                        List.of("Drama", "Tragedy"), false),
                record(900004, "Paradise Lost", "Milton, John", 1608, 1674,
                        List.of("Epic poetry", "Religion", "Poetry"), true),
                record(900005, "The Pilgrim's Progress", "Bunyan, John", 1628, 1688,
                        List.of("Allegory", "Religion", "Fiction"), true),
                record(900006, "Gulliver's Travels", "Swift, Jonathan", 1667, 1745,
                        List.of("Satire", "Adventure", "Fiction"), true),
                record(900007, "Pride and Prejudice", "Austen, Jane", 1775, 1817,
                        List.of("Romance", "Fiction"), true)
        );
    }

    private static BookRecord record(int id, String title, String author,
                                     int birthYear, int deathYear,
                                     List<String> subjects, boolean hasPlainText) {
        String resource = hasPlainText ? "/fake_gutenberg/" + id + ".txt" : null;
        // These URLs are deliberately non-working: only the fake DAO serves the text.
        String base = "https://example.invalid/gutenberg/" + id;
        Map<String, String> formats = hasPlainText
                ? Map.of("text/plain; charset=utf-8", base + ".txt", "text/html", base + ".html")
                : Map.of("text/html", base + ".html");
        GutenbergBook book = new GutenbergBook(id, title, List.of(author), formats);
        return new BookRecord(book, birthYear, deathYear, subjects, resource);
    }

    private static final class BookRecord {
        private final GutenbergBook book;
        private final int birthYear;
        private final int deathYear;
        private final List<String> subjects;
        private final String resourcePath;

        private BookRecord(GutenbergBook book, int birthYear, int deathYear,
                           List<String> subjects, String resourcePath) {
            this.book = book;
            this.birthYear = birthYear;
            this.deathYear = deathYear;
            this.subjects = List.copyOf(subjects);
            this.resourcePath = resourcePath;
        }
    }
}
