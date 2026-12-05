package use_case.gutenberg_import;

import entities.GutenbergBook;

/** Input data representing the book selected from Gutenberg search results. */
public class ImportInputData {
    private final GutenbergBook book;

    public ImportInputData(GutenbergBook book) {
        this.book = book;
    }

    public GutenbergBook getBook() {
        return book;
    }
}
