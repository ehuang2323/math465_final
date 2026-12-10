#Number of true neighbors missing from the predicted set.
def index_loss(true_index, pred_index):
    overlap = 0
    for i in true_index:
        if i in pred_index:
            overlap += 1
    return len(true_index) - overlap
