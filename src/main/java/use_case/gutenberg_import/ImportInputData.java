package use_case.gutenberg_import;

import entities.GutenbergBook;

/** Input data representing the book selected from Gutenberg search results. */
public class ImportInputData {
    private final GutenbergBook book;

    /**
     * Creates input data for importing the given book.
     *
     * @param book the selected Gutenberg book
     */
    public ImportInputData(GutenbergBook book) {
        this.book = book;
    }

    public GutenbergBook getBook() {
        return book;
    }
}
