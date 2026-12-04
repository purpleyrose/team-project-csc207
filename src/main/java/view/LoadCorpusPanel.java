package view;

import interface_adapter.load_corpus.LoadCorpusController;
import interface_adapter.load_corpus.LoadCorpusViewModel;
import use_case.load_corpus.LoadCorpusOutputData;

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
import javax.swing.filechooser.FileNameExtensionFilter;
import javax.swing.JTextField;
import javax.swing.ListSelectionModel;
import javax.swing.event.DocumentEvent;
import javax.swing.event.DocumentListener;
import java.awt.Dimension;
import java.awt.BorderLayout;
import java.awt.Font;
import java.awt.GridBagConstraints;
import java.awt.GridBagLayout;
import java.awt.GridLayout;
import java.awt.Insets;
import java.io.File;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Lets users select local text files and see the load result.
 */
public class LoadCorpusPanel extends JPanel{

    /**
     * Creates the panel for selecting local text files and displaying the load result.
     *
     * @param controller sends the selected file paths to the Load Corpus use case
     * @param viewModel viewModel provides status updates for the message label
     */
    public LoadCorpusPanel(LoadCorpusController controller, LoadCorpusViewModel viewModel){
        setBackground(Theme.BACKGROUND);
        setLayout(new GridBagLayout());
        setBorder(BorderFactory.createEmptyBorder(24, 24, 24, 24));

        JFileChooser chooser = new JFileChooser();
        chooser.setMultiSelectionEnabled(true);
        chooser.setFileFilter(new FileNameExtensionFilter("Text files", "txt"));
        chooser.setAcceptAllFileFilterUsed(false);

        FlatButton loadButton = new FlatButton("Load Text files...", false);
        loadButton.addActionListener(event -> {
            if(chooser.showOpenDialog(this) == JFileChooser.APPROVE_OPTION){

                List<Path> paths = new ArrayList<>();

                for(File file : chooser.getSelectedFiles()){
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

        RoundedPanel filesCard = card();
        JTextField searchField = new JTextField();
        searchField.setFont(Theme.sans(Font.PLAIN, 14f));

        DefaultListModel<String> searchResults = new DefaultListModel<>();
        JList<String> historyList = new JList<>(searchResults);
        historyList.setFixedCellHeight(28);
        historyList.setFont(Theme.sans(Font.PLAIN, 14f));

        JScrollPane historyScroll = new JScrollPane(historyList);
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
        filesCard.add(fileContent, BorderLayout.NORTH);

        LoadCorpusOutputData[] currentCorpus = new  LoadCorpusOutputData[1];

        searchField.getDocument().addDocumentListener(new DocumentListener() {
            @Override
            public void insertUpdate(DocumentEvent event) {
                refreshSearch(searchField.getText(), currentCorpus[0], searchResults);
            }

            @Override
            public void removeUpdate(DocumentEvent event) {
                refreshSearch(searchField.getText(), currentCorpus[0], searchResults);
            }

            @Override
            public void changedUpdate(DocumentEvent event) {
                refreshSearch(searchField.getText(), currentCorpus[0], searchResults);
            }
        });

        JLabel ready = Theme.caption("No corpus loaded");
        JPanel heading = new JPanel(new BorderLayout());
        heading.setOpaque(false);
        heading.add(Theme.title("Your corpus"), BorderLayout.WEST);
        RoundedPanel readyBadge = new RoundedPanel(new BorderLayout(), Theme.BACKGROUND, null, Theme.CONTROL_RADIUS);
        readyBadge.setBorder(BorderFactory.createEmptyBorder(4, 10, 4, 10));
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

        JLabel status = Theme.caption("Select one or more .txt files.");
        JPanel summary = new JPanel();
        summary.setOpaque(false);
        summary.setLayout(new BoxLayout(summary, BoxLayout.Y_AXIS));
        heading.setAlignmentX(LEFT_ALIGNMENT);
        stats.setAlignmentX(LEFT_ALIGNMENT);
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

        JScrollPane sources =  new JScrollPane(sourceList);
        sources.setPreferredSize(new Dimension(0, 116));
        sourceList.setSelectionMode(ListSelectionModel.SINGLE_SELECTION);

        FlatButton removeButton = new FlatButton("Remove selected file", false);
        removeButton.setEnabled(false);

        sourceList.addListSelectionListener(event -> {
            removeButton.setEnabled(sourceList.getSelectedIndex() >= 0);
        });

        removeButton.addActionListener(event -> {
            int selectedIndex = sourceList.getSelectedIndex();
            if(selectedIndex >= 0){
                controller.removeSource(selectedIndex);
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
            if(event.getValueIsAdjusting() || currentCorpus[0] == null){
                return;
            }

            LoadCorpusOutputData corpus = currentCorpus[0];
            int index = sourceList.getSelectedIndex();

            if(index >= 0 && index < corpus.getActiveSources().size()){
                String text = corpus.getActiveSources().get(index).getText();

                int end = text.codePoints().limit(600).map(Character::charCount).sum();
                preview.setText(text.substring(0, end) + (end < text.length() ? "..." : ""));
            }else{
                preview.setText(corpus.getFileCount() == 0
                        ? "Load a file to see its text here."
                        : corpus.getPreview());
            }

            preview.setCaretPosition(0);
        });

        JPanel previewSection = new JPanel(new BorderLayout(0, 8));
        previewSection.setOpaque(false);
        previewSection.add(Theme.overline("Preview"), BorderLayout.NORTH);
        previewSection.add(new JScrollPane(preview), BorderLayout.CENTER);

        JPanel sourceHeading = new JPanel(new BorderLayout());
        sourceHeading.setOpaque(false);
        sourceHeading.add(Theme.overline("Local sources"), BorderLayout.WEST);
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
            if("message".equals(event.getPropertyName())){
                status.setText((String) event.getNewValue());
            }else if("corpus".equals(event.getPropertyName())) {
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

                refreshSearch(searchField.getText(), corpus, searchResults);

            }
        });

        GridBagConstraints columns = new GridBagConstraints();
        columns.gridx = 0;
        columns.gridy = 0;
        columns.weightx = 0.3;
        columns.weighty = 1.0;
        columns.fill = GridBagConstraints.BOTH;
        columns.insets = new Insets(0, 0, 0, 12);
        add(filesCard, columns);

        columns.gridx = 1;
        columns.weightx = 0.7;
        columns.insets = new Insets(0, 12, 0, 0);
        add(corpusCard, columns);
    }

    private static RoundedPanel card(){
        RoundedPanel panel = new RoundedPanel(new BorderLayout(0, 16), Theme.SURFACE, Theme.BORDER, Theme.CARD_RADIUS);
        panel.setBorder(BorderFactory.createEmptyBorder(20, 20, 20, 20));
        return panel;
    }

    private static RoundedPanel statTile(JLabel value, String caption){
        RoundedPanel tile = new RoundedPanel(new BorderLayout(0, 4), Theme.BACKGROUND, null, Theme.CONTROL_RADIUS);
        tile.setBorder(BorderFactory.createEmptyBorder(10, 12, 10, 12));
        value.setFont(Theme.mono(18f));
        value.setForeground(Theme.INK);
        tile.add(value, BorderLayout.NORTH);
        tile.add(Theme.caption(caption), BorderLayout.SOUTH);
        return tile;
    }

    private static void refreshSearch(String query, LoadCorpusOutputData corpus, DefaultListModel<String> results){
        results.clear();
        if(corpus == null){
            return;
        }

        String search = query.trim().toLowerCase();
        for(LoadCorpusOutputData.Source source : corpus.getUploadHistory()){
            String name = source.getName().toLowerCase();
            String text = source.getText().toLowerCase();
            if(name.contains(search) || text.contains(search)){
                boolean active = corpus.getActiveSources().contains(source);
                results.addElement(source.getName() + (active ? "" : " (Not in corpus)"));
            }
        }
    }
}
