package use_case.gutenberg_search;

/** Presenter-facing boundary for Gutenberg search results or errors. */
public interface SearchOutputBoundary {
    void prepareSuccessView(SearchOutputData outputData);

    void prepareFailView(String error);
}
