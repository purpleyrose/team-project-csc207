package use_case.gutenberg_import;

import entities.Corpus;

/** Access to the same active corpus used by Load Corpus and Train Model. */
public interface ImportCorpusDataAccessInterface {
    Corpus getCorpus();

    void setActiveCorpus(Corpus corpus);
}
