package use_case.load_corpus;

import entities.Corpus;
import entities.CorpusSource;
import entities.SourceType;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Loads and validates local text files before saving the active corpus.
 */
public class LoadCorpusInteractor implements LoadCorpusInputBoundary {
    private final CorpusFileReader reader;
    private final CorpusStore store;
    private final LoadCorpusOutputBoundary presenter;
    private final int minimumLength;

    public LoadCorpusInteractor(CorpusFileReader reader, CorpusStore store, LoadCorpusOutputBoundary presenter, int minimumLength){
        this.reader = reader;
        this.store = store;
        this.presenter = presenter;
        this.minimumLength = minimumLength;
    }

    /**
     * Loads the selected files and reports the result
     * @param inputData the paths of the selected files
     */
    @Override
    public void execute(LoadCorpusInputData inputData){
        List<Path> paths = inputData.getPaths();

        if(paths.isEmpty()){
            presenter.prepareFailView("Select at least one text file.");
            return;
        }

        List<CorpusSource> sources = new ArrayList<>();

        for(Path path : paths){
            String fileName = path.getFileName().toString();

            try{
                String text = reader.readFile(path);
                sources.add(new CorpusSource(fileName, SourceType.LOCAL_FILE, text));
            } catch(IOException exception){
                presenter.prepareFailView("Could not read " + fileName + ".");
                return;
            }
        }

        Corpus corpus = new Corpus(sources, minimumLength);

        if(!corpus.isLargeEnoughToTrain()){
            presenter.prepareFailView("The corpus must contain nonblank text and be at least " + minimumLength + " characters long.");
            return;
        }

        store.setActiveCorpus(corpus);
        presenter.prepareSuccessView(new LoadCorpusOutputData(sources.size(), corpus.size()));
    }
}
