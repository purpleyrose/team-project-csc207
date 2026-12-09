package interface_adapter.corpus_overview;

import entities.Corpus;
import entities.CorpusSource;
import entities.SourceType;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import javax.swing.SwingUtilities;

/** Converts the shared Corpus entity into one UI snapshot for the Corpus screen. */
public final class CorpusOverviewPresenter {
    private static final int PREVIEW_CODE_POINTS = 600;
    private final CorpusOverviewViewModel viewModel;

    /**
     * Creates a presenter that updates the given view model.
     *
     * @param viewModel the view model to update with corpus snapshots
     */
    public CorpusOverviewPresenter(CorpusOverviewViewModel viewModel) {
        this.viewModel = Objects.requireNonNull(viewModel, "viewModel");
    }

    /**
     * Posts the latest corpus state to the Swing EDT. Always queues the notification,
     * so LoadCorpusPresenter can complete its own notifications first.
     */
    public void present(Corpus corpus) {
        CorpusOverviewViewModel.OverviewState snapshot = snapshot(corpus);
        SwingUtilities.invokeLater(() -> viewModel.show(snapshot));
    }

    /** Pure conversion method; useful for offline testing. */
    public static CorpusOverviewViewModel.OverviewState snapshot(Corpus corpus) {
        if (corpus == null) {
            return new CorpusOverviewViewModel.OverviewState(List.of(), 0, 0, false, "");
        }

        List<CorpusOverviewViewModel.SourceView> sources = new ArrayList<>();
        int localIndex = 0;
        for (CorpusSource source : corpus.getSources()) {
            boolean local = source.getSourceType() == SourceType.LOCAL_FILE;
            String type = local ? "Local file" : "Project Gutenberg";
            sources.add(new CorpusOverviewViewModel.SourceView(
                    source.getTitle(), type, abbreviate(source.getText()),
                    local ? localIndex++ : -1));
        }

        String fullText = corpus.getFullText();
        long unique = fullText.codePoints().distinct().count();
        return new CorpusOverviewViewModel.OverviewState(
                sources, fullText.length(), unique,
                corpus.isLargeEnoughToTrain(), abbreviate(fullText));
    }

    private static String abbreviate(String text) {
        if (text == null || text.isEmpty()) {
            return "";
        }
        int end = text.offsetByCodePoints(0, Math.min(PREVIEW_CODE_POINTS,
                text.codePointCount(0, text.length())));
        return text.substring(0, end) + (end < text.length() ? "..." : "");
    }
}
