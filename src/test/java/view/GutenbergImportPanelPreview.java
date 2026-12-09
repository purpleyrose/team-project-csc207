package view;

import interface_adapter.gutenberg_import.ImportController;
import interface_adapter.gutenberg_import.ImportPresenter;
import interface_adapter.gutenberg_import.ImportViewModel;
import interface_adapter.gutenberg_search.SearchController;
import interface_adapter.gutenberg_search.SearchPresenter;
import interface_adapter.gutenberg_search.SearchViewModel;
import java.awt.Dimension;
import java.util.List;
import java.util.Map;
import javax.swing.JFrame;
import javax.swing.JScrollPane;
import javax.swing.SwingUtilities;
import use_case.gutenberg_import.ImportInputBoundary;
import use_case.gutenberg_import.ImportOutputData;
import use_case.gutenberg_search.SearchBookOutputData;
import use_case.gutenberg_search.SearchInputBoundary;
import use_case.gutenberg_search.SearchOutputData;

/**
 * Optional preview: run this main method in IntelliJ to see Step 3 without
 * modifying AppBuilder or relying on Gutendex/network availability.
 */
public final class GutenbergImportPanelPreview {
    private GutenbergImportPanelPreview() {}

    /**
     * Opens the Gutenberg import panel preview window with stubbed search and import use cases.
     *
     * @param args ignored
     */
    public static void main(String[] args) {
        SwingUtilities.invokeLater(() -> {
            SearchViewModel searchModel = new SearchViewModel();
            SearchPresenter searchPresenter = new SearchPresenter(searchModel);
            SearchInputBoundary searchUseCase = data -> searchPresenter.prepareSuccessView(
                    new SearchOutputData(List.of(
                            new SearchBookOutputData(1080, "A Modest Proposal",
                                    List.of("Jonathan Swift"), Map.of(
                                    "text/plain; charset=utf-8", "https://example.invalid/1080.txt",
                                    "application/epub+zip", "https://example.invalid/1080.epub")),
                            new SearchBookOutputData(1524, "Hamlet",
                                    List.of("William Shakespeare"), Map.of(
                                    "text/plain; charset=utf-8", "https://example.invalid/1524.txt")),
                            new SearchBookOutputData(42, "An EPUB-only sample",
                                    List.of("Example Author"), Map.of(
                                    "application/epub+zip", "https://example.invalid/42.epub"))
                    )));

            ImportViewModel importModel = new ImportViewModel();
            ImportPresenter importPresenter = new ImportPresenter(importModel);
            ImportInputBoundary importUseCase = data -> importPresenter.prepareSuccessView(
                    new ImportOutputData(data.getBook().getId(), data.getBook().getTitle(),
                            19495, 27000, 2, true));

            GutenbergImportPanel panel = new GutenbergImportPanel(
                    new SearchController(searchUseCase, searchModel), searchModel,
                    new ImportController(importUseCase, importModel), importModel);

            JFrame frame = new JFrame("Text Generation Studio — Gutenberg UI Preview");
            frame.setDefaultCloseOperation(JFrame.DISPOSE_ON_CLOSE);
            JScrollPane scroll = new JScrollPane(panel);
            scroll.setBorder(null);
            frame.setContentPane(scroll);
            frame.setSize(new Dimension(520, 790));
            frame.setLocationRelativeTo(null);
            frame.setVisible(true);
        });
    }
}
