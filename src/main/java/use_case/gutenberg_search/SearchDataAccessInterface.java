package use_case.gutenberg_search;

import entities.GutenbergBook;
import java.util.List;

/** Data-access boundary used by the Gutenberg search interactor. */
public interface SearchDataAccessInterface {
    /**
     * Searches the first page of books (up to 32), as the current Gutendex DAO does.
     * A null year means that bound is not specified.
     * When bySubject is false, query searches title/author; otherwise it searches topics.
     */
    List<GutenbergBook> searchBooks(String query, Integer authorYearStart,
                                   Integer authorYearEnd, boolean bySubject);
}
