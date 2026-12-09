
package data_access;

import entities.GutenbergBook;
import java.util.List;
import java.util.Map;
import use_case.gutenberg_import.GutenbergTextCleaner;

/**
 * Manual demonstration that downloads A Modest Proposal directly from Project Gutenberg and
 * prints the raw and cleaned character counts. This is not a JUnit test.
 */
public class GutenbergLiveDownloadDemo {

    /**
     * Downloads the book from a hard-coded Gutenberg URL, cleans it, and prints a preview.
     *
     * @param args unused
     */
    public static void main(String[] args) {

        // Manually provide Gutenberg metadata,
        // bypassing the unavailable Gutendex API.
        GutenbergBook book = new GutenbergBook(
                1080,
                "A Modest Proposal",
                List.of("Jonathan Swift"),
                Map.of(
                        "text/plain; charset=utf-8",
                        "https://www.gutenberg.org/cache/epub/1080/pg1080.txt"
                )
        );

        // Test the actual HTTP download DAO.
        GutendexDownloadDataAccessObject downloader =
                new GutendexDownloadDataAccessObject();

        System.out.println("Starting download...");

        String rawText = downloader.downloadPlainText(book);

        System.out.println("Download successful!");
        System.out.println("Raw characters: " + rawText.length());

        // Test text processing separately.
        String cleanedText = GutenbergTextCleaner.clean(rawText);

        System.out.println("Cleaned characters: " + cleanedText.length());

        System.out.println("\nFirst 500 characters:\n");
        System.out.println(
                cleanedText.substring(
                        0,
                        Math.min(500, cleanedText.length())
                )
        );
    }
}

