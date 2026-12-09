package use_case.gutenberg_search;

/** The entry point for searching the Gutenberg catalogue. */
public interface SearchInputBoundary {
    /**
     * Runs a catalogue search.
     *
     * @param inputData the search terms and filters
     */
    void execute(SearchInputData inputData);
}
