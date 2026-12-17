# Structural Equation Modeling (SEM) Analysis for Milk Sensory Evaluation
# Author: Data Analysis System
# Date: 2025

# Load required libraries
library(lavaan)
library(semPlot)
library(corrplot)
library(ggplot2)
library(gridExtra)
library(dplyr)
library(psych)
library(networkD3)
library(visNetwork)
library(igraph)
library(RColorBrewer)
library(ggcorrplot)
library(factoextra)
library(FactoMineR)

# Set working directory and load data
setwd(".")
data <- read.csv("yc.csv", stringsAsFactors = FALSE)

# Data preprocessing
# Separate Y variables (sensory attributes) and X variables (chemical compounds)
y_vars <- c("Milky", "Fatty", "Cooked", "Oxidized", "Sweet", "Fresh", "Preference")
x_vars <- setdiff(names(data), y_vars)

# Remove variables with too many zeros (less than 20% non-zero values)
non_zero_prop <- sapply(data[x_vars], function(x) sum(x != 0) / length(x))
selected_x_vars <- x_vars[non_zero_prop >= 0.2]

# Create final dataset
final_data <- data[c(selected_x_vars, y_vars)]

# Standardize the data
final_data_scaled <- as.data.frame(scale(final_data))

# Function to create beautiful plots
create_publication_plots <- function(data, x_vars, y_vars) {
  
  # Set up color palettes
  colors_main <- brewer.pal(8, "Set2")
  colors_corr <- brewer.pal(11, "RdYlBu")
  
  # Plot 1: Correlation Matrix of Sensory Attributes
  p1 <- ggcorrplot(cor(data[y_vars]), 
                   hc.order = TRUE,
                   type = "lower",
                   lab = TRUE,
                   lab_size = 3,
                   method = "circle",
                   colors = c("#6D9EC1", "white", "#E46726"),
                   title = "A. Correlation Matrix of Sensory Attributes",
                   ggtheme = theme_minimal()) +
    theme(plot.title = element_text(size = 12, face = "bold", hjust = 0.5),
          axis.text.x = element_text(angle = 45, hjust = 1, size = 10),
          axis.text.y = element_text(size = 10),
          legend.title = element_text(size = 10))
  
  # Plot 2: PCA Biplot
  pca_result <- PCA(data[x_vars], graph = FALSE)
  p2 <- fviz_pca_biplot(pca_result, 
                        repel = TRUE,
                        col.ind = "#696969",
                        col.var = "#E46726",
                        alpha.ind = 0.6,
                        alpha.var = 0.8,
                        title = "B. PCA Biplot of Chemical Compounds",
                        labelsize = 3) +
    theme_minimal() +
    theme(plot.title = element_text(size = 12, face = "bold", hjust = 0.5),
          legend.position = "bottom")
  
  # Plot 3: Factor Analysis Loadings
  fa_result <- fa(data[y_vars], nfactors = 2, rotate = "varimax")
  loadings_df <- as.data.frame(fa_result$loadings[])
  loadings_df$Variable <- rownames(loadings_df)
  loadings_long <- reshape2::melt(loadings_df, id.vars = "Variable")
  
  p3 <- ggplot(loadings_long, aes(x = Variable, y = value, fill = variable)) +
    geom_bar(stat = "identity", position = "dodge", alpha = 0.8) +
    scale_fill_manual(values = c("#6D9EC1", "#E46726")) +
    labs(title = "C. Factor Loadings of Sensory Attributes",
         x = "Sensory Attributes", y = "Factor Loadings",
         fill = "Factor") +
    theme_minimal() +
    theme(plot.title = element_text(size = 12, face = "bold", hjust = 0.5),
          axis.text.x = element_text(angle = 45, hjust = 1, size = 10),
          legend.position = "bottom")
  
  # Plot 4: Distribution of Preference Scores
  p4 <- ggplot(data, aes(x = Preference)) +
    geom_histogram(aes(y = ..density..), bins = 20, fill = "#6D9EC1", alpha = 0.7, color = "white") +
    geom_density(color = "#E46726", size = 1.2) +
    labs(title = "D. Distribution of Preference Scores",
         x = "Preference Score", y = "Density") +
    theme_minimal() +
    theme(plot.title = element_text(size = 12, face = "bold", hjust = 0.5))
  
  # Plot 5: Sensory Profile Radar Chart (using top 3 clusters)
  set.seed(123)
  kmeans_result <- kmeans(data[y_vars], centers = 3)
  cluster_means <- aggregate(data[y_vars], by = list(kmeans_result$cluster), mean)
  
  # Prepare data for radar chart
  radar_data <- cluster_means[, -1]
  radar_data <- rbind(rep(max(data[y_vars]), ncol(radar_data)),
                      rep(min(data[y_vars]), ncol(radar_data)),
                      radar_data)
  
  # Create a simple version using ggplot
  cluster_long <- reshape2::melt(cluster_means, id.vars = "Group.1")
  p5 <- ggplot(cluster_long, aes(x = variable, y = value, group = Group.1, color = factor(Group.1))) +
    geom_line(size = 1.2, alpha = 0.8) +
    geom_point(size = 3, alpha = 0.8) +
    scale_color_manual(values = c("#6D9EC1", "#E46726", "#69B578")) +
    labs(title = "E. Sensory Profiles by Cluster",
         x = "Sensory Attributes", y = "Mean Score",
         color = "Cluster") +
    theme_minimal() +
    theme(plot.title = element_text(size = 12, face = "bold", hjust = 0.5),
          axis.text.x = element_text(angle = 45, hjust = 1, size = 10),
          legend.position = "bottom")
  
  # Plot 6: Feature Importance (using random forest)
  library(randomForest)
  rf_model <- randomForest(Preference ~ ., data = data[c(selected_x_vars[1:20], "Preference")])
  importance_df <- data.frame(
    Variable = names(rf_model$importance[, 1]),
    Importance = rf_model$importance[, 1]
  )
  importance_df <- importance_df[order(importance_df$Importance, decreasing = TRUE), ][1:15, ]
  
  p6 <- ggplot(importance_df, aes(x = reorder(Variable, Importance), y = Importance)) +
    geom_bar(stat = "identity", fill = "#E46726", alpha = 0.8) +
    coord_flip() +
    labs(title = "F. Feature Importance for Preference Prediction",
         x = "Chemical Compounds", y = "Importance") +
    theme_minimal() +
    theme(plot.title = element_text(size = 12, face = "bold", hjust = 0.5),
          axis.text.y = element_text(size = 9))
  
  return(list(p1 = p1, p2 = p2, p3 = p3, p4 = p4, p5 = p5, p6 = p6))
}

# Create SEM model
create_sem_model <- function(data, x_vars, y_vars) {
  
  # Define measurement model (latent factors)
  measurement_model <- '
    # Latent factors
    Flavor =~ Milky + Fatty + Sweet
    Quality =~ Fresh + Cooked + Oxidized
    
    # Structural model
    Preference ~ Flavor + Quality
    
    # Covariances
    Flavor ~~ Quality
  '
  
  # Fit the model
  fit <- sem(measurement_model, data = data[y_vars], std.lv = TRUE)
  
  return(fit)
}

# Create advanced network visualization
create_network_plot <- function(data, y_vars) {

  # Calculate correlations
  cor_matrix <- cor(data[y_vars])

  # Create network data with multiple thresholds
  threshold <- 0.25
  edges <- data.frame()

  for(i in 1:(nrow(cor_matrix)-1)) {
    for(j in (i+1):ncol(cor_matrix)) {
      if(abs(cor_matrix[i,j]) > threshold) {
        edges <- rbind(edges, data.frame(
          from = rownames(cor_matrix)[i],
          to = colnames(cor_matrix)[j],
          weight = abs(cor_matrix[i,j]),
          correlation = cor_matrix[i,j],
          color = ifelse(cor_matrix[i,j] > 0, "#FF6B35", "#004E89"),
          width = abs(cor_matrix[i,j]) * 8,
          title = paste("Correlation:", round(cor_matrix[i,j], 3))
        ))
      }
    }
  }

  # Create nodes with different colors for different types
  node_colors <- c(
    "Milky" = "#FFD23F",      # Golden yellow for positive flavor
    "Fatty" = "#FF8C42",      # Orange for richness
    "Sweet" = "#FF6B9D",      # Pink for sweetness
    "Fresh" = "#06FFA5",      # Green for freshness
    "Cooked" = "#B83A4B",     # Red for negative attribute
    "Oxidized" = "#8B0000",   # Dark red for defect
    "Preference" = "#4ECDC4"  # Teal for outcome
  )

  nodes <- data.frame(
    id = y_vars,
    label = y_vars,
    size = c(25, 25, 20, 20, 25, 22, 35)[1:length(y_vars)],  # Preference larger
    color = node_colors[y_vars],
    borderWidth = 3,
    borderColor = "#2B2B2B",
    font.size = 16,
    font.color = "#2B2B2B",
    shadow = TRUE
  )

  # Create interactive network plot
  network_plot <- visNetwork(nodes, edges, width = "100%", height = "700px") %>%
    visOptions(highlightNearest = list(enabled = TRUE, hover = TRUE),
               nodesIdSelection = TRUE,
               selectedBy = "color") %>%
    visPhysics(stabilization = TRUE,
               solver = "forceAtlas2Based",
               forceAtlas2Based = list(gravitationalConstant = -50)) %>%
    visLayout(randomSeed = 42) %>%
    visNodes(borderWidth = 3, shadow = TRUE,
             font = list(size = 16, color = "#2B2B2B", face = "arial")) %>%
    visEdges(shadow = TRUE, smooth = list(enabled = TRUE, type = "curvedCW")) %>%
    visInteraction(navigationButtons = TRUE, hover = TRUE) %>%
    visLegend(width = 0.2, position = "right", main = "Sensory Attributes")

  return(network_plot)
}

# Create circular network plot (like the reference image)
create_circular_network <- function(data, y_vars) {

  # Calculate correlations
  cor_matrix <- cor(data[y_vars])

  # Create igraph object
  threshold <- 0.2
  adj_matrix <- ifelse(abs(cor_matrix) > threshold & cor_matrix != 1,
                       abs(cor_matrix), 0)

  g <- graph_from_adjacency_matrix(adj_matrix, mode = "undirected",
                                   weighted = TRUE, diag = FALSE)

  # Set vertex attributes with gradient colors
  vertex_colors <- c("#FFD23F", "#FF8C42", "#B83A4B", "#8B0000",
                     "#FF6B9D", "#06FFA5", "#4ECDC4")

  V(g)$color <- vertex_colors[1:length(y_vars)]
  V(g)$size <- c(30, 30, 25, 25, 30, 28, 40)[1:length(y_vars)]
  V(g)$label.cex <- 1.3
  V(g)$label.color <- "#2B2B2B"
  V(g)$label.font <- 2
  V(g)$frame.color <- "#2B2B2B"
  V(g)$frame.width <- 3

  # Set edge attributes
  edge_weights <- E(g)$weight
  E(g)$width <- edge_weights * 8
  E(g)$color <- ifelse(cor_matrix[cor_matrix != 1 & abs(cor_matrix) > threshold] > 0,
                       "#FF6B35", "#004E89")
  E(g)$alpha <- 0.7

  return(g)
}

# Main analysis function
main_analysis <- function() {
  
  cat("Starting SEM Analysis for Milk Sensory Evaluation\n")
  cat("================================================\n\n")
  
  # Create plots
  cat("Creating publication-quality plots...\n")
  plots <- create_publication_plots(final_data_scaled, selected_x_vars, y_vars)
  
  # Create combined plot
  combined_plot <- grid.arrange(
    plots$p1, plots$p2, plots$p3, 
    plots$p4, plots$p5, plots$p6,
    ncol = 3, nrow = 2,
    top = "Structural Equation Modeling Analysis of Milk Sensory Evaluation"
  )
  
  # Save the combined plot
  ggsave("SEM_Analysis_Combined_Plot.png", combined_plot, 
         width = 16, height = 10, dpi = 300, bg = "white")
  
  # Create and save individual plots
  ggsave("Plot1_Correlation_Matrix.png", plots$p1, width = 8, height = 6, dpi = 300, bg = "white")
  ggsave("Plot2_PCA_Biplot.png", plots$p2, width = 8, height = 6, dpi = 300, bg = "white")
  ggsave("Plot3_Factor_Loadings.png", plots$p3, width = 8, height = 6, dpi = 300, bg = "white")
  ggsave("Plot4_Preference_Distribution.png", plots$p4, width = 8, height = 6, dpi = 300, bg = "white")
  ggsave("Plot5_Sensory_Profiles.png", plots$p5, width = 8, height = 6, dpi = 300, bg = "white")
  ggsave("Plot6_Feature_Importance.png", plots$p6, width = 8, height = 6, dpi = 300, bg = "white")
  
  # Perform SEM analysis
  cat("Performing SEM analysis...\n")
  sem_fit <- create_sem_model(final_data_scaled, selected_x_vars, y_vars)
  
  # Create SEM path diagram
  png("SEM_Path_Diagram.png", width = 1200, height = 800, res = 300, bg = "white")
  semPaths(sem_fit, 
           what = "std", 
           layout = "tree2",
           style = "lisrel",
           nCharNodes = 8,
           edge.label.cex = 0.8,
           node.label.cex = 1.0,
           edge.color = "black",
           node.color = c("#FFD700", "#90EE90", "#FF4500"),
           title = TRUE,
           title.cex = 1.2,
           mar = c(3, 3, 3, 3))
  title("G. SEM Path Diagram", cex.main = 1.5, font.main = 2)
  dev.off()
  
  # Print SEM results
  cat("\nSEM Model Results:\n")
  cat("==================\n")
  print(summary(sem_fit, fit.measures = TRUE, standardized = TRUE))
  
  # Create network visualization
  cat("\nCreating network visualization...\n")
  network_plot <- create_network_plot(final_data_scaled, y_vars)
  
  # Save network plot as HTML
  visSave(network_plot, "Network_Visualization.html")
  
  # Create multiple network visualizations
  library(igraph)

  # 1. Circular network (like reference image)
  g_circular <- create_circular_network(final_data_scaled, y_vars)

  png("Network_Plot_Circular.png", width = 1200, height = 1200, res = 300, bg = "white")
  par(mar = c(2, 2, 4, 2), bg = "white")

  # Create circular layout with better spacing
  layout_circle <- layout_in_circle(g_circular)

  plot(g_circular,
       layout = layout_circle,
       vertex.label.dist = 2.5,
       vertex.label.degree = 0,
       vertex.label.family = "Arial",
       main = "Network Analysis of Sensory Attributes",
       cex.main = 1.8,
       font.main = 2,
       col.main = "#2B2B2B")

  # Add enhanced legend
  legend("bottomleft",
         legend = c("Positive Correlation", "Negative Correlation", "Preference", "Flavor Attributes", "Quality Attributes"),
         col = c("#FF6B35", "#004E89", "#4ECDC4", "#FFD23F", "#06FFA5"),
         pch = c(NA, NA, 19, 19, 19),
         lty = c(1, 1, NA, NA, NA),
         lwd = c(3, 3, NA, NA, NA),
         pt.cex = c(NA, NA, 2, 2, 2),
         cex = 1.1,
         bg = "white",
         box.col = "#2B2B2B")
  dev.off()

  # 2. Force-directed network
  png("Network_Plot_Force.png", width = 1200, height = 1000, res = 300, bg = "white")
  par(mar = c(2, 2, 4, 2), bg = "white")

  layout_force <- layout_with_fr(g_circular, niter = 1000)

  plot(g_circular,
       layout = layout_force,
       vertex.label.dist = 1.8,
       vertex.label.degree = 0,
       vertex.label.family = "Arial",
       main = "Force-Directed Network of Sensory Relationships",
       cex.main = 1.8,
       font.main = 2,
       col.main = "#2B2B2B")
  dev.off()

  # 3. Hierarchical network
  png("Network_Plot_Hierarchical.png", width = 1200, height = 1000, res = 300, bg = "white")
  par(mar = c(2, 2, 4, 2), bg = "white")

  # Create hierarchical layout with Preference at top
  layout_hier <- matrix(c(
    0, 3,      # Preference at top center
    -2, 1,     # Milky
    -1, 1,     # Fatty
    1, 1,      # Sweet
    2, 1,      # Fresh
    -1, -1,    # Cooked
    1, -1      # Oxidized
  ), ncol = 2, byrow = TRUE)

  plot(g_circular,
       layout = layout_hier,
       vertex.label.dist = 1.5,
       vertex.label.degree = 0,
       vertex.label.family = "Arial",
       main = "Hierarchical Network of Sensory Attributes",
       cex.main = 1.8,
       font.main = 2,
       col.main = "#2B2B2B")
  dev.off()
  
  cat("\n", rep("=", 60), "\n")
  cat("SEM ANALYSIS COMPLETED SUCCESSFULLY!\n")
  cat(rep("=", 60), "\n\n")

  cat("Generated Publication-Quality Figures:\n")
  cat("=====================================\n")
  cat("📊 Main Combined Figure:\n")
  cat("   - SEM_Analysis_Combined_Plot.png (6-panel figure)\n\n")

  cat("📈 Individual Analysis Plots:\n")
  cat("   - Plot1_Correlation_Matrix.png\n")
  cat("   - Plot2_PCA_Biplot.png\n")
  cat("   - Plot3_Factor_Loadings.png\n")
  cat("   - Plot4_Preference_Distribution.png\n")
  cat("   - Plot5_Sensory_Profiles.png\n")
  cat("   - Plot6_Feature_Importance.png\n\n")

  cat("🔗 Network Visualizations:\n")
  cat("   - Network_Plot_Circular.png (Circular layout)\n")
  cat("   - Network_Plot_Force.png (Force-directed)\n")
  cat("   - Network_Plot_Hierarchical.png (Hierarchical)\n")
  cat("   - Network_Visualization.html (Interactive)\n\n")

  cat("📋 SEM Model Outputs:\n")
  cat("   - SEM_Path_Diagram.png (Path diagram)\n\n")

  cat("All figures are high-resolution (300 DPI) and publication-ready!\n")
  cat("English labels, no text overlap, professional styling.\n")
  
  return(list(plots = plots, sem_fit = sem_fit, network_plot = network_plot))
}

# Run the analysis
if(file.exists("yc.csv")) {
  results <- main_analysis()
} else {
  cat("Error: yc.csv file not found in current directory!\n")
}
