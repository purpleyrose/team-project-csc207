package use_case.gutenberg_import;

import entities.Corpus;
import entities.CorpusSource;
import entities.GutenbergBook;
import entities.SourceType;
import java.util.List;
import java.util.Objects;

/** Imports a Gutenberg book into the existing shared training corpus. */
public class ImportInteractor implements ImportInputBoundary {
    private final DownloadDataAccessInterface downloadDataAccessInterface;
    private final ImportCorpusDataAccessInterface corpusDataAccessInterface;
    private final ImportOutputBoundary presenter;

    /**
     * Creates an import interactor.
     *
     * @param downloadDataAccessInterface source of plain-text book content
     * @param corpusDataAccessInterface access to the shared active corpus
     * @param presenter output boundary for success and failure results
     * @throws NullPointerException if any argument is null
     */
    public ImportInteractor(DownloadDataAccessInterface downloadDataAccessInterface,
                            ImportCorpusDataAccessInterface corpusDataAccessInterface,
                            ImportOutputBoundary presenter) {
        this.downloadDataAccessInterface = Objects.requireNonNull(downloadDataAccessInterface);
        this.corpusDataAccessInterface = Objects.requireNonNull(corpusDataAccessInterface);
        this.presenter = Objects.requireNonNull(presenter);
    }

    @Override
    public void execute(ImportInputData inputData) {
        if (inputData == null || inputData.getBook() == null) {
            presenter.prepareFailView("Select a Gutenberg book to import.");
            return;
        }

        GutenbergBook book = inputData.getBook();
        if (book.getId() <= 0 || book.getTitle() == null || book.getTitle().isBlank()) {
            presenter.prepareFailView("The selected book has invalid metadata.");
            return;
        }

        // Prevent a duplicate Gutenberg import without making another HTTP request.
        Corpus activeCorpus = corpusDataAccessInterface.getCorpus();
        if (activeCorpus != null) {
            boolean alreadyImported = activeCorpus.getSources().stream()
                    .anyMatch(source -> source.getSourceType() == SourceType.GUTENBERG
                            && Objects.equals(source.getGutenbergId(), book.getId()));
            if (alreadyImported) {
                presenter.prepareFailView("This Gutenberg book is already in the corpus.");
                return;
            }
        }

        // Do all download and cleaning work before changing the active corpus.
        final String cleanedText;
        try {
            String rawText = downloadDataAccessInterface.downloadPlainText(book);
            cleanedText = GutenbergTextCleaner.clean(rawText);
        } catch (RuntimeException exception) {
            presenter.prepareFailView("Could not download or process \"" + book.getTitle()
                    + "\": " + describe(exception));
            return;
        }

        if (cleanedText.isBlank()) {
            presenter.prepareFailView("The selected book contains no usable text.");
            return;
        }

        final ImportOutputData outputData;
        try {
            Corpus current = corpusDataAccessInterface.getCorpus();
            if (current == null) {
                current = new Corpus(List.of());
            }

            CorpusSource imported = new CorpusSource(
                    book.getTitle(), SourceType.GUTENBERG, cleanedText,
                    book.getId(), book.getAuthors());

            // The entity preserves the existing sources and minimum training length.
            Corpus updated = current.withAddedSource(imported);
            corpusDataAccessInterface.setActiveCorpus(updated);

            outputData = new ImportOutputData(
                    book.getId(), book.getTitle(), cleanedText.length(),
                    updated.size(), updated.getSources().size(), updated.isLargeEnoughToTrain());
        } catch (RuntimeException exception) {
            presenter.prepareFailView("Could not update the corpus: " + describe(exception));
            return;
        }

        presenter.prepareSuccessView(outputData);
    }

    private static String describe(RuntimeException exception) {
        String message = exception.getMessage();
        return message == null || message.isBlank() ? "Unexpected error." : message;
    }
}
