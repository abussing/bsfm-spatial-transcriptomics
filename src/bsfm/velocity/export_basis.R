# Export mgcv's thin-plate regression spline s(x, y, bs="tp", k=K, m=M, xt=list(max.knots=MK))
# exactly as mgcv builds it, so Python can evaluate it identically (checked against PredictMat).
# Usage: Rscript export_basis.R cells.csv test_points.csv out_dir K M MK
suppressMessages(library(mgcv))
a <- commandArgs(TRUE)
cells <- read.csv(a[1]); test <- read.csv(a[2]); out <- a[3]
K <- as.integer(a[4]); M <- as.integer(a[5]); MK <- as.integer(a[6])
dir.create(out, showWarnings = FALSE, recursive = TRUE)
# scale.penalty = FALSE: export the true thin-plate bending energy. mgcv's default rescales S by
# a design-dependent factor (convenient for gam's optimizer), which would make the smoothing
# parameter mean different things on different tissues. The default factor is recorded so older
# lambda values convert exactly: lambda_true = lambda_default_scaled / default_penalty_scale.
spec <- s(x, y, bs = "tp", k = K, m = M, xt = list(max.knots = MK))
sm <- smoothCon(spec, data = cells, absorb.cons = FALSE, scale.penalty = FALSE)[[1]]
default_scale <- smoothCon(spec, data = cells, absorb.cons = FALSE, scale.penalty = TRUE)[[1]]$S.scale
write.csv(sm$Xu, file.path(out, "Xu.csv"), row.names = FALSE)
write.csv(sm$UZ, file.path(out, "UZ.csv"), row.names = FALSE)
write.csv(sm$S[[1]], file.path(out, "S.csv"), row.names = FALSE)
write.csv(PredictMat(sm, test), file.path(out, "predictmat.csv"), row.names = FALSE)
writeLines(as.character(sm$shift), file.path(out, "shift.txt"))
writeLines(sprintf('{"k": %d, "m": %d, "max_knots": %d, "knots": %d, "null_dim": %d, "scale_penalty": false, "default_penalty_scale": %.17g, "mgcv": "%s"}',
           K, M, MK, nrow(sm$Xu), sm$null.space.dim, default_scale, as.character(packageVersion("mgcv"))), file.path(out, "meta.json"))
