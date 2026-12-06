package use_case.load_corpus;

/**
 * Defines how the application starts a Load Corpus request.
 */
public interface LoadCorpusInputBoundary {
    /**
     * Load text from the selected files.
     *
     * @param inputData the selected file paths
     */
    void execute(LoadCorpusInputData inputData);
}
