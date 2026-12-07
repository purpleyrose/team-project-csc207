package use_case.load_corpus;

import entities.Corpus;

/**
 * Stores corpus that will be used for training.
 */
public interface CorpusStore {

    /**
     * Replaces the active corpus.
     */
    void setActiveCorpus(Corpus corpus);

    /**
     * Optional read operation for use cases that preserve existing sources.
     * Existing write-only test doubles remain source-compatible.
     * Production InMemoryCorpusStore overrides this method.
     */
    default Corpus getCorpus() {
        return null;
    }
}
