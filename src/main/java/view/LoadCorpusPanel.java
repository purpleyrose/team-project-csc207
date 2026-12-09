package view;

import interface_adapter.corpus_overview.CorpusOverviewViewModel;
import interface_adapter.load_corpus.LoadCorpusController;
import interface_adapter.load_corpus.LoadCorpusViewModel;
import java.awt.BorderLayout;
import java.awt.CardLayout;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.GridBagConstraints;
import java.awt.GridBagLayout;
import java.awt.GridLayout;
import java.awt.Insets;
import java.io.File;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Consumer;
import javax.swing.BorderFactory;
import javax.swing.Box;
import javax.swing.BoxLayout;
import javax.swing.DefaultListModel;
import javax.swing.JFileChooser;
import javax.swing.JLabel;
import javax.swing.JList;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTextArea;
import javax.swing.JTextField;
import javax.swing.ListSelectionModel;
import javax.swing.SwingUtilities;
import javax.swing.event.DocumentEvent;
import javax.swing.event.DocumentListener;
import javax.swing.filechooser.FileNameExtensionFilter;
import use_case.load_corpus.LoadCorpusOutputData;

/**
 * Lets users select local text files and see the load result.
 */
public class LoadCorpusPanel extends JPanel {
    /** Card name of the local-file controls. */
    private static final String LOCAL_FILES = "Local files";
    /** Card name of the Gutenberg search and import controls. */
    private static final String GUTENBERG = "Project Gutenberg";

    /** Shows one source's controls at a time. */
    private final CardLayout sourceCards = new CardLayout();
    /** Holds each source's controls as a card. */
    private final JPanel sourcePages = new JPanel(sourceCards);
    /** Switches between the sources. */
    private final SegmentedControl sourceTabs = new SegmentedControl(Theme.BORDER);
    /** Holds {@link #sourceTabs}; hidden while there is only one source to pick. */
    private final JPanel sourceTabRow = new JPanel(new FlowLayout(FlowLayout.LEADING, 0, 0));
    private Consumer<CorpusOverviewViewModel.OverviewState> overviewRenderer;

    /**
     * Creates the panel for selecting local text files and displaying the load result.
     *
     * @param controller sends the selected file paths to the Load Corpus use case
     * @param viewModel viewModel provides status updates for the message label
     */
    public LoadCorpusPanel(LoadCorpusController controller, LoadCorpusViewModel viewModel) {
        setBackground(Theme.BACKGROUND);
        setLayout(new GridBagLayout());
        setBorder(BorderFactory.createEmptyBorder(24, 24, 24, 24));

        JFileChooser chooser = new JFileChooser();
        chooser.setMultiSelectionEnabled(true);
        chooser.setFileFilter(new FileNameExtensionFilter("Text files", "txt"));
        chooser.setAcceptAllFileFilterUsed(false);

        FlatButton loadButton = new FlatButton("Load Text files...", false);
        loadButton.addActionListener(event -> {
            if (chooser.showOpenDialog(this) == JFileChooser.APPROVE_OPTION) {

                List<Path> paths = new ArrayList<>();

                for (File file : chooser.getSelectedFiles()) {
                    paths.add(file.toPath());
                }

                controller.execute(paths);
            }
        });

        JPanel controls = new JPanel(new GridLayout(0, 1, 0, 10));
        controls.setOpaque(false);
        controls.add(Theme.title("Add text"));
        controls.add(Theme.overline("From your computer"));
        controls.add(loadButton);

        JTextField searchField = new JTextField();
        searchField.setFont(Theme.sans(Font.PLAIN, 14f));
        searchField.setForeground(Theme.INK);
        searchField.setCaretColor(Theme.INK);
        searchField.setBorder(Theme.inputBorder(Theme.BORDER));

        JPanel historyRows = new JPanel();
        historyRows.setLayout(new BoxLayout(historyRows, BoxLayout.Y_AXIS));
        historyRows.setBackground(Theme.SURFACE);

        JScrollPane historyScroll = new JScrollPane(historyRows);
        historyScroll.setPreferredSize(new Dimension(0, 140));
        historyScroll.setBorder(BorderFactory.createLineBorder(Theme.BORDER));

        JLabel searchLabel = Theme.overline("Search uploaded files");
        searchLabel.setLabelFor(searchField);

        JPanel search = new JPanel(new BorderLayout(0, 8));
        search.setOpaque(false);
        search.add(searchLabel, BorderLayout.NORTH);
        search.add(searchField, BorderLayout.CENTER);

        search.add(historyScroll, BorderLayout.SOUTH);

        JPanel fileContent = new JPanel(new BorderLayout(0, 20));
        fileContent.setOpaque(false);
        fileContent.add(controls, BorderLayout.NORTH);
        fileContent.add(search, BorderLayout.CENTER);
        RoundedPanel filesCard = card();
        filesCard.add(fileContent, BorderLayout.NORTH);

        LoadCorpusOutputData[] currentCorpus = new LoadCorpusOutputData[1];

        searchField.getDocument().addDocumentListener(new DocumentListener() {
            @Override
            public void insertUpdate(DocumentEvent event) {
                refreshSearch(searchField.getText(), currentCorpus[0], historyRows, controller);
            }

            @Override
            public void removeUpdate(DocumentEvent event) {
                refreshSearch(searchField.getText(), currentCorpus[0], historyRows, controller);
            }

            @Override
            public void changedUpdate(DocumentEvent event) {
                refreshSearch(searchField.getText(), currentCorpus[0], historyRows, controller);
            }
        });

        JPanel heading = new JPanel(new BorderLayout());
        heading.setOpaque(false);
        heading.add(Theme.title("Your corpus"), BorderLayout.WEST);
        RoundedPanel readyBadge = new RoundedPanel(
                new BorderLayout(), Theme.BACKGROUND, null, Theme.CONTROL_RADIUS);
        readyBadge.setBorder(BorderFactory.createEmptyBorder(4, 10, 4, 10));
        JLabel ready = Theme.caption("No corpus loaded");
        readyBadge.add(ready, BorderLayout.CENTER);
        heading.add(readyBadge, BorderLayout.EAST);

        JLabel files = new JLabel("-");
        JLabel characters = new JLabel("-");
        JLabel unique = new JLabel("-");

        JPanel stats = new JPanel(new GridLayout(1, 3, 10, 0));
        stats.setOpaque(false);
        stats.add(statTile(files, "sources"));
        stats.add(statTile(characters, "characters"));
        stats.add(statTile(unique, "unique characters"));

        JPanel summary = new JPanel();
        summary.setOpaque(false);
        summary.setLayout(new BoxLayout(summary, BoxLayout.Y_AXIS));
        heading.setAlignmentX(LEFT_ALIGNMENT);
        stats.setAlignmentX(LEFT_ALIGNMENT);
        JLabel status = Theme.caption("Select one or more .txt files.");
        status.setAlignmentX(LEFT_ALIGNMENT);
        summary.add(Theme.fixHeight(heading));
        summary.add(Box.createVerticalStrut(14));
        summary.add(Theme.fixHeight(stats));
        summary.add(Box.createVerticalStrut(10));
        summary.add(status);

        DefaultListModel<String> sourceNames = new DefaultListModel<>();
        JList<String> sourceList = new JList<>(sourceNames);
        sourceList.setFixedCellHeight(28);
        sourceList.setFont(Theme.sans(Font.PLAIN, 14f));

        JScrollPane sources = new JScrollPane(sourceList);
        sources.setBorder(BorderFactory.createLineBorder(Theme.BORDER, 1, true));
        sources.setPreferredSize(new Dimension(0, 116));
        sourceList.setSelectionMode(ListSelectionModel.SINGLE_SELECTION);

        FlatButton removeButton = new FlatButton("Remove selected file", false);
        removeButton.setEnabled(false);

        CorpusOverviewViewModel.OverviewState[] currentOverview =
                new CorpusOverviewViewModel.OverviewState[1];
        sourceList.addListSelectionListener(event -> {
            int index = sourceList.getSelectedIndex();
            boolean canRemove = index >= 0;
            if (canRemove && currentOverview[0] != null) {
                canRemove = index < currentOverview[0].sources().size()
                        && currentOverview[0].sources().get(index).isLocalFile();
            }
            removeButton.setEnabled(canRemove);
        });

        removeButton.addActionListener(event -> {
            int selectedIndex = sourceList.getSelectedIndex();
            if (selectedIndex >= 0) {
                if (currentOverview[0] != null) {
                    if (selectedIndex < currentOverview[0].sources().size()) {
                        int localIndex = currentOverview[0].sources()
                                .get(selectedIndex).localIndex();
                        if (localIndex >= 0) {
                            controller.removeSource(localIndex);
                        }
                    }
                } else {
                    controller.removeSource(selectedIndex);
                }
            }
        });

        sources.setBorder(BorderFactory.createLineBorder(Theme.BORDER));

        JTextArea preview = new JTextArea("Load a file to see its text here.", 7, 28);
        preview.setEditable(false);
        preview.setLineWrap(true);
        preview.setWrapStyleWord(true);
        preview.setFont(Theme.sans(Font.PLAIN, 14f));
        preview.setForeground(Theme.INK);
        preview.setBackground(Theme.BACKGROUND);
        preview.setBorder(BorderFactory.createEmptyBorder(10, 12, 10, 12));

        sourceList.addListSelectionListener(event -> {
            if (event.getValueIsAdjusting()) {
                return;
            }
            if (currentOverview[0] != null) {
                int index = sourceList.getSelectedIndex();
                preview.setText(index >= 0 && index < currentOverview[0].sources().size()
                        ? currentOverview[0].sources().get(index).preview()
                        : currentOverview[0].preview());
                preview.setCaretPosition(0);
                return;
            }
            if (currentCorpus[0] == null) {
                return;
            }

            LoadCorpusOutputData corpus = currentCorpus[0];
            int index = sourceList.getSelectedIndex();

            if (index >= 0 && index < corpus.getActiveSources().size()) {
                String text = corpus.getActiveSources().get(index).getText();

                int end = text.codePoints().limit(600).map(Character::charCount).sum();
                preview.setText(text.substring(0, end) + (end < text.length() ? "..." : ""));
            } else {
                preview.setText(corpus.getFileCount() == 0
                        ? "Load a file to see its text here."
                        : corpus.getPreview());
            }

            preview.setCaretPosition(0);
        });

        JPanel previewSection = new JPanel(new BorderLayout(0, 8));
        previewSection.setOpaque(false);
        previewSection.add(Theme.overline("Preview"), BorderLayout.NORTH);
        JScrollPane previewScroll = new JScrollPane(preview);
        previewScroll.setBorder(BorderFactory.createLineBorder(Theme.BORDER, 1, true));
        previewSection.add(previewScroll, BorderLayout.CENTER);

        JPanel sourceHeading = new JPanel(new BorderLayout());
        sourceHeading.setOpaque(false);
        sourceHeading.add(Theme.overline("Active sources"), BorderLayout.WEST);
        sourceHeading.add(removeButton, BorderLayout.EAST);

        JPanel sourceSection = new JPanel(new BorderLayout(0, 8));
        sourceSection.setOpaque(false);
        sourceSection.add(sourceHeading, BorderLayout.NORTH);
        sourceSection.add(sources, BorderLayout.CENTER);

        JPanel details = new JPanel(new BorderLayout(0, 14));
        details.setOpaque(false);
        details.add(sourceSection, BorderLayout.NORTH);
        details.add(previewSection, BorderLayout.CENTER);

        JPanel corpusContent = new JPanel(new BorderLayout(0, 16));
        corpusContent.setOpaque(false);
        corpusContent.add(summary, BorderLayout.NORTH);
        corpusContent.add(details, BorderLayout.CENTER);

        RoundedPanel corpusCard = card();
        corpusCard.add(corpusContent, BorderLayout.CENTER);

        viewModel.addPropertyChangeListener(event -> {
            if ("message".equals(event.getPropertyName())) {
                status.setText((String) event.getNewValue());
            } else if ("corpus".equals(event.getPropertyName())) {
                LoadCorpusOutputData corpus = (LoadCorpusOutputData) event.getNewValue();
                currentCorpus[0] = corpus;

                files.setText(String.format("%,d", corpus.getFileCount()));
                characters.setText(String.format("%,d", corpus.getTextLength()));
                unique.setText(String.format("%,d", corpus.getUniqueCharacters()));

                sourceNames.clear();
                for (String name : corpus.getSourceNames()) {
                    sourceNames.addElement(name);
                }

                preview.setText(corpus.getFileCount() == 0
                        ? "Load a file to see its text here."
                        : corpus.getPreview());
                preview.setCaretPosition(0);

                if (corpus.isReadyToTrain()) {
                    ready.setText("Big enough to train");
                    ready.setForeground(Theme.SUCCESS);
                    readyBadge.setColors(Theme.SUCCESS_SOFT, null);
                } else {
                    ready.setText(corpus.getFileCount() == 0
                            ? "No corpus loaded" : "Corpus too small");
                    ready.setForeground(Theme.MUTED);
                    readyBadge.setColors(Theme.BACKGROUND, null);
                }

                refreshSearch(searchField.getText(), corpus, historyRows, controller);

            }
        });

        GridBagConstraints columns = new GridBagConstraints();
        columns.gridx = 0;
        columns.gridy = 0;
        columns.weightx = 0.5;
        columns.weighty = 1.0;
        columns.fill = GridBagConstraints.BOTH;
        columns.insets = new Insets(0, 0, 0, 12);
        sourcePages.setOpaque(false);
        sourcePages.add(filesCard, LOCAL_FILES);
        sourceTabs.addOption(LOCAL_FILES, () -> sourceCards.show(sourcePages, LOCAL_FILES));
        sourceTabRow.setOpaque(false);
        sourceTabRow.add(sourceTabs);
        sourceTabRow.setVisible(false);
        JPanel sourceColumn = new JPanel(new BorderLayout(0, 12));
        sourceColumn.setOpaque(false);
        sourceColumn.add(sourceTabRow, BorderLayout.NORTH);
        sourceColumn.add(sourcePages, BorderLayout.CENTER);
        add(sourceColumn, columns);

        columns.gridx = 1;
        columns.weightx = 0.5;
        columns.insets = new Insets(0, 12, 0, 0);
        add(corpusCard, columns);
        // Mirror the entire active corpus in the right-hand summary. This uses presentation
        // snapshots, so the Swing view does not depend on the concrete corpus store.
        overviewRenderer = state -> {
            currentOverview[0] = state;
            files.setText(String.format("%,d", state.sources().size()));
            characters.setText(String.format("%,d", state.textLength()));
            unique.setText(String.format("%,d", state.uniqueCharacters()));
            sourceNames.clear();
            for (CorpusOverviewViewModel.SourceView source : state.sources()) {
                sourceNames.addElement(source.isLocalFile()
                        ? source.title() : "[Gutenberg] " + source.title());
            }
            sourceList.clearSelection();
            removeButton.setEnabled(false);
            preview.setText(state.sources().isEmpty()
                    ? "Load a file or import a Gutenberg book to see text here."
                    : state.preview());
            preview.setCaretPosition(0);
            if (state.readyForTraining()) {
                ready.setText("Big enough to train");
                ready.setForeground(Theme.SUCCESS);
                readyBadge.setColors(Theme.SUCCESS_SOFT, null);
            } else {
                ready.setText(state.sources().isEmpty() ? "No corpus loaded" : "Corpus too small");
                ready.setForeground(Theme.MUTED);
                readyBadge.setColors(Theme.BACKGROUND, null);
            }
        };
    }

    /**
     * Adds the Gutenberg search/import controls as a second source, and shows the switch
     * between Local files and Project Gutenberg.
     *
     * @param panel the Gutenberg search and import panel
     * @throws IllegalStateException if a Gutenberg panel was already added
     */
    public void setGutenbergImportPanel(GutenbergImportPanel panel) {
        if (sourceTabRow.isVisible()) {
            throw new IllegalStateException("Gutenberg tab is already configured");
        }
        JScrollPane scroll = new JScrollPane(panel);
        scroll.getVerticalScrollBar().setUnitIncrement(16);
        scroll.setHorizontalScrollBarPolicy(JScrollPane.HORIZONTAL_SCROLLBAR_NEVER);
        scroll.setBorder(BorderFactory.createEmptyBorder());
        scroll.setOpaque(false);
        scroll.getViewport().setOpaque(false);
        sourcePages.add(scroll, GUTENBERG);
        sourceTabs.addOption(GUTENBERG, () -> sourceCards.show(sourcePages, GUTENBERG));
        sourceTabRow.setVisible(true);
        revalidate();
    }

    /** Connects the display to a provider-independent summary of the active corpus. */
    public void bindCorpusOverview(CorpusOverviewViewModel model) {
        model.addPropertyChangeListener(event -> {
            if ("state".equals(event.getPropertyName())) {
                Runnable update = () -> overviewRenderer.accept(model.getState());
                if (SwingUtilities.isEventDispatchThread()) {
                    update.run();
                } else {
                    SwingUtilities.invokeLater(update);
                }
            }
        });
        overviewRenderer.accept(model.getState());
    }

    private static RoundedPanel card() {
        RoundedPanel panel = new RoundedPanel(
                new BorderLayout(0, 16), Theme.SURFACE, Theme.BORDER, Theme.CARD_RADIUS);
        panel.setBorder(BorderFactory.createEmptyBorder(20, 20, 20, 20));
        return panel;
    }

    private static RoundedPanel statTile(JLabel value, String caption) {
        RoundedPanel tile = new RoundedPanel(
                new BorderLayout(0, 4), Theme.BACKGROUND, null, Theme.CONTROL_RADIUS);
        tile.setBorder(BorderFactory.createEmptyBorder(10, 12, 10, 12));
        value.setFont(Theme.mono(18f));
        value.setForeground(Theme.INK);
        tile.add(value, BorderLayout.NORTH);
        tile.add(Theme.caption(caption), BorderLayout.SOUTH);
        return tile;
    }

    /**
     * Shows uploaded files that match the search by filename, author, or file contents.
     *
     * @param query the text entered in the search box
     * @param corpus the current corpus summary and upload history
     * @param rows the panel that displays the search results
     * @param controller the controller used to add a file back to the corpus
     */
    private static void refreshSearch(String query, LoadCorpusOutputData corpus, JPanel rows,
                                      LoadCorpusController controller) {
        rows.removeAll();

        if (corpus != null) {
            String search = query.trim().toLowerCase();

            for (LoadCorpusOutputData.Source source : corpus.getUploadHistory()) {
                String author = readAuthor(source.getText());
                boolean authorMatches = !"Unknown author".equals(author)
                        && author.toLowerCase().contains(search);

                if (source.getName().toLowerCase().contains(search) || authorMatches
                        || source.getText().toLowerCase().contains(search)) {
                    JPanel row = new JPanel(new BorderLayout(12, 0));
                    row.setOpaque(false);
                    row.setBorder(BorderFactory.createEmptyBorder(6, 4, 6, 4));

                    JPanel labels = new JPanel(new BorderLayout(0, 3));
                    labels.setOpaque(false);
                    labels.add(new JLabel(source.getName()), BorderLayout.NORTH);
                    labels.add(Theme.caption(author), BorderLayout.SOUTH);
                    row.add(labels, BorderLayout.CENTER);

                    if (corpus.getActiveSources().contains(source)) {
                        JLabel added = Theme.caption("Added √");
                        added.setForeground(Theme.SUCCESS);
                        row.add(added, BorderLayout.EAST);
                    } else {
                        FlatButton add = new FlatButton("Add", false);
                        add.setFont(Theme.sans(Font.BOLD, 12f));
                        add.setBorder(BorderFactory.createEmptyBorder());
                        add.setPreferredSize(new Dimension(52, 24));
                        add.addActionListener(event ->
                                controller.execute(List.of(source.getPath())));

                        JPanel buttonSlot = new JPanel(new GridBagLayout());
                        buttonSlot.setOpaque(false);
                        buttonSlot.add(add);
                        row.add(buttonSlot, BorderLayout.EAST);
                    }

                    rows.add(Theme.fixHeight(row));
                }
            }
        }

        rows.revalidate();
        rows.repaint();

    }

    /**
     * Reads a byline or looks for a standalone author name below the title.
     *
     * @param text the contents of the uploaded file
     * @return the author's name, or "Unknown author" if no name is found
     */
    private static String readAuthor(String text) {
        String[] lines = text.split("\\R", 11);
        String lineAfterTitle = "";
        boolean foundTitle = false;

        for (int i = 0; i < Math.min(10, lines.length); i++) {
            String line = lines[i].trim();
            if (line.isEmpty()) {
                continue;
            }

            if (line.regionMatches(true, 0, "by ", 0, 3)) {
                String name = line.substring(3).trim();
                if (!name.isEmpty()) {
                    return name;
                }
            }

            if (!foundTitle) {
                foundTitle = true;
            } else if (lineAfterTitle.isEmpty()) {
                lineAfterTitle = line;
            }
        }

        String[] words = lineAfterTitle.split(" ");
        int wordCount = 0;
        boolean allWordsStartWithCapital = true;

        for (String word : words) {
            if (!word.isEmpty()) {
                wordCount++;
                if (!Character.isUpperCase(word.charAt(0))) {
                    allWordsStartWithCapital = false;
                }
            }
        }

        if (wordCount >= 2 && allWordsStartWithCapital && ! lineAfterTitle.startsWith("Chapter ")) {
            return lineAfterTitle;
        }

        return "Unknown author";
    }
}
