u# Install Required R Packages for SEM Analysis
# Run this script first before running the main analysis

cat("Installing required R packages for SEM analysis...\n")
cat("This may take several minutes depending on your internet connection.\n\n")

# List of required packages
required_packages <- c(
  "lavaan",        # SEM analysis
  "semPlot",       # SEM plotting
  "corrplot",      # Correlation plots
  "ggplot2",       # Grammar of graphics
  "gridExtra",     # Grid arrangements
  "dplyr",         # Data manipulation
  "psych",         # Psychological statistics
  "networkD3",     # Network visualizations
  "visNetwork",    # Interactive networks
  "igraph",        # Graph analysis
  "RColorBrewer",  # Color palettes
  "ggcorrplot",    # Correlation plots with ggplot2
  "factoextra",    # Factor analysis extras
  "FactoMineR",    # Factor analysis
  "randomForest",  # Random forest
  "reshape2"       # Data reshaping
)

# Function to install packages if not already installed
install_if_missing <- function(packages) {
  for (pkg in packages) {
    if (!require(pkg, character.only = TRUE, quietly = TRUE)) {
      cat(paste("Installing package:", pkg, "\n"))
      install.packages(pkg, dependencies = TRUE, repos = "https://cran.r-project.org/")
      
      # Try to load the package
      if (require(pkg, character.only = TRUE, quietly = TRUE)) {
        cat(paste("✓ Successfully installed and loaded:", pkg, "\n"))
      } else {
        cat(paste("✗ Failed to install:", pkg, "\n"))
      }
    } else {
      cat(paste("✓ Package already available:", pkg, "\n"))
    }
  }
}

# Install packages
install_if_missing(required_packages)

cat("\n" , rep("=", 50), "\n")
cat("Package installation completed!\n")
cat("You can now run the SEM analysis script.\n")
cat(rep("=", 50), "\n")
