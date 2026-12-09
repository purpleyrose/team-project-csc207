package use_case.gutenberg_import;

import entities.Corpus;

/** Access to the same active corpus used by Load Corpus and Train Model. */
public interface ImportCorpusDataAccessInterface {
    /**
     * Returns the currently active corpus.
     *
     * @return the active corpus, or null if none has been set
     */
    Corpus getCorpus();

    /**
     * Replaces the active corpus.
     *
     * @param corpus the corpus to make active
     */
    void setActiveCorpus(Corpus corpus);
}
