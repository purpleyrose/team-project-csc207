package data_access;

import entities.Corpus;
import use_case.load_corpus.CorpusStore;
import use_case.train_model.TrainModelDataAccessInterface;
import use_case.gutenberg_import.ImportCorpusDataAccessInterface;

import java.util.List;

/**
 * Holds active corpus for Load Corpus and Train Model
 */
public class InMemoryCorpusStore implements CorpusStore, TrainModelDataAccessInterface, ImportCorpusDataAccessInterface{
    private Corpus corpus = new Corpus(List.of());

    @Override
    public void setActiveCorpus(Corpus corpus){
        this.corpus = corpus;
    }

    @Override
    public Corpus getCorpus(){
        return corpus;
    }
}
