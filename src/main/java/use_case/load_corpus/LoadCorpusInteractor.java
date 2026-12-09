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
    private final List<LoadCorpusOutputData.Source> activeSources = new ArrayList<>();
    private final List<LoadCorpusOutputData.Source> uploadHistory = new ArrayList<>();

    /**
     * Creates the Load Corpus use case.
     *
     * @param reader the reader used to read selected files
     * @param store where the active corpus is saved
     * @param presenter the recipient of the result
     * @param minimumLength the minimum corpus length required for training
     */
    public LoadCorpusInteractor(CorpusFileReader reader, CorpusStore store,
                                LoadCorpusOutputBoundary presenter, int minimumLength) {
        this.reader = reader;
        this.store = store;
        this.presenter = presenter;
        this.minimumLength = minimumLength;
    }

    /**
     * Loads the selected files or removes a source from the active corpus.
     *
     * @param inputData the paths of the selected files
     */
    @Override
    public void execute(LoadCorpusInputData inputData) {
        if (inputData.isRemoval()) {
            removeSource(inputData.getSourceIndex());
            return;
        }

        List<Path> paths = inputData.getPaths();
        if (paths.isEmpty()) {
            presenter.prepareFailView("Select at least one text file.");
            return;
        }

        List<LoadCorpusOutputData.Source> loadedSources = new ArrayList<>();
        for (Path path : paths) {
            Path filePath = path.toAbsolutePath().normalize();
            if (activeSources.stream().anyMatch(source -> source.getPath().equals(filePath))
                    || loadedSources.stream()
                            .anyMatch(source -> source.getPath().equals(filePath))) {
                continue;
            }

            String fileName = path.getFileName().toString();
            try {
                loadedSources.add(new LoadCorpusOutputData.Source(
                        filePath, fileName, reader.readFile(path)));
            } catch (IOException exception) {
                presenter.prepareFailView("Could not read " + fileName + ".");
                return;
            }
        }

        if (loadedSources.isEmpty()) {
            presenter.prepareFailView("Those files are already in the corpus");
            return;
        }

        List<LoadCorpusOutputData.Source> combinedSources = new ArrayList<>(activeSources);
        combinedSources.addAll(loadedSources);
        Corpus corpus = buildCorpus(combinedSources);

        if (!corpus.isLargeEnoughToTrain()) {
            presenter.prepareFailView("The corpus must contain nonblank text and be at least "
                    + minimumLength + " characters long.");
            return;
        }

        activeSources.clear();
        activeSources.addAll(combinedSources);

        for (LoadCorpusOutputData.Source loadedSource : loadedSources) {
            uploadHistory.removeIf(previous -> previous.getPath().equals(loadedSource.getPath()));
            uploadHistory.add(loadedSource);
        }

        saveAndPresent(corpus);
    }

    /**
     * Removes one sources and saves the remaining corpus, even when it is empty.
     *
     * @param sourceIndex the zero-based position of the source in the active list
     */
    private void removeSource(int sourceIndex) {
        if (sourceIndex < 0 || sourceIndex >= activeSources.size()) {
            presenter.prepareFailView("Select a source to remove.");
            return;
        }

        activeSources.remove(sourceIndex);
        saveAndPresent(buildCorpus(activeSources));
    }

    /**
     *Builds a corpus from the given local files in their existing order.
     *
     * @param files the names and contents of the files to include
     * @return the corpus configured with the minimum training length
     */
    private Corpus buildCorpus(List<LoadCorpusOutputData.Source> files) {
        List<CorpusSource> sources = new ArrayList<>();
        Corpus previous = store.getCorpus();
        if (previous != null) {
            for (CorpusSource source : previous.getSources()) {
                if (source.getSourceType() != SourceType.LOCAL_FILE) {
                    sources.add(source);
                }
            }
        }
        for (LoadCorpusOutputData.Source file : files) {
            sources.add(new CorpusSource(file.getName(), SourceType.LOCAL_FILE, file.getText()));
        }
        return new Corpus(sources, minimumLength);
    }

    /**
     * Saves the active corpus for training and sends its statistics and text preview to the
     * presenter.
     *
     * @param corpus the uploaded corpus after loading or removing files
     */
    private void saveAndPresent(Corpus corpus) {
        String text = corpus.getFullText();
        int previewEnd = text.codePoints().limit(600).map(Character::charCount).sum();
        String preview = text.substring(0, previewEnd);
        if (previewEnd < text.length()) {
            preview += "...";
        }

        store.setActiveCorpus(corpus);
        presenter.prepareSuccessView(new LoadCorpusOutputData(
                activeSources,
                uploadHistory,
                text.length(),
                preview,
                text.codePoints().distinct().count(),
                corpus.isLargeEnoughToTrain()));
    }
}
