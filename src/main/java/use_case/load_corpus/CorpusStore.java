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
}
