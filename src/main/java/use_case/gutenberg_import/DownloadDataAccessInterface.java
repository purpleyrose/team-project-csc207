package use_case.gutenberg_import;

import entities.GutenbergBook;

/** Data-access boundary for obtaining the plain-text content of a chosen book. */
public interface DownloadDataAccessInterface {
    /**
     * Returns the raw plain-text edition, including any Gutenberg header/footer.
     * A separate cleaning step removes those markers before corpus import.
     *
     * @throws IllegalArgumentException if the book is not recognised
     * @throws IllegalStateException if a plain-text edition cannot be obtained
     */
    String downloadPlainText(GutenbergBook book);
}
