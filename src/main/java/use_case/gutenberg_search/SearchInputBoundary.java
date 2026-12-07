package use_case.gutenberg_search;

/** The entry point for searching the Gutenberg catalogue. */
public interface SearchInputBoundary {
    void execute(SearchInputData inputData);
}
