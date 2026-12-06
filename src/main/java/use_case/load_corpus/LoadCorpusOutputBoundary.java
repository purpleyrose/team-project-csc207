package use_case.load_corpus;

/**
 * Defines how the Load Corpus use case report its result.
 */
public interface LoadCorpusOutputBoundary {

    /**
     * Reports a successful load.
     *
     * @param outputData the number of files and characters loaded
     */
    void prepareSuccessView(LoadCorpusOutputData outputData);

    /**
     * Reports a failed load.
     *
     * @param error the message explaining why loading failed
     */
    void prepareFailView(String error);
}
