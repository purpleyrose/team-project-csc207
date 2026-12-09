package data_access;

import entities.GutenbergBook;
import java.util.List;
import java.util.Locale;
import use_case.gutenberg_import.GutenbergTextCleaner;

/**
 * Optional manual integration demonstration. Run its main() in IntelliJ.
 * This is NOT a JUnit test and is never run by `mvn test`.
 */
public final class GutenbergDirectDownloadDemo {
    private GutenbergDirectDownloadDemo() {}

    /**
     * Searches Gutendex for a plain-text edition of A Modest Proposal, downloads and cleans it,
     * and prints the character counts and the start of the cleaned text.
     *
     * @param args unused
     */
    public static void main(String[] args) {
        GutendexSearchDataAccessObject search = new GutendexSearchDataAccessObject();
        GutendexDownloadDataAccessObject download = new GutendexDownloadDataAccessObject();

        // Pick a modest-sized public-domain work and require a text/plain format.
        List<GutenbergBook> results = search.searchBooks("A Modest Proposal", null, null, false);
        GutenbergBook selected = results.stream()
                .filter(book -> book.getFormats().keySet().stream()
                        .anyMatch(key -> key.toLowerCase(Locale.ROOT).startsWith("text/plain")))
                .findFirst()
                .orElseThrow(() -> new IllegalStateException(
                        "No matching book with a plain-text edition"));

        System.out.println("Book: " + selected.getTitle() + " (" + selected.getId() + ")");
        String raw = download.downloadPlainText(selected);
        String cleaned = GutenbergTextCleaner.clean(raw);
        System.out.println("Downloaded characters: " + raw.length());
        System.out.println("Cleaned characters: " + cleaned.length());
        System.out.println(cleaned.substring(0, Math.min(cleaned.length(), 600)));
    }
}
