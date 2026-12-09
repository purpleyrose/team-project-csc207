package use_case.gutenberg_search;

/** Presenter-facing boundary for Gutenberg search results or errors. */
public interface SearchOutputBoundary {
    /**
     * Presents a successful search, possibly with no results.
     *
     * @param outputData the books found
     */
    void prepareSuccessView(SearchOutputData outputData);

    /**
     * Presents a failed search.
     *
     * @param error a message describing why the search failed
     */
    void prepareFailView(String error);
}
