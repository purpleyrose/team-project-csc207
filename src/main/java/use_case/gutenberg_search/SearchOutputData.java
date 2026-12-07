package use_case.gutenberg_search;

import java.util.List;
import java.util.Objects;

/** Successful Gutenberg search result, including a possibly empty book list. */
public class SearchOutputData {
    private final List<SearchBookOutputData> books;

    public SearchOutputData(List<SearchBookOutputData> books) {
        this.books = List.copyOf(Objects.requireNonNull(books));
    }

    public List<SearchBookOutputData> getBooks() {
        return books;
    }
}
