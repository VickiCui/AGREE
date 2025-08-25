import torch
import torch.nn.functional as F  # noqa: N812
import torch.nn as nn
from torch.nn import CrossEntropyLoss
import numpy as np
from scipy.ndimage import label
from typing import Union, Tuple

def analyze_attention_clusters(attention_tensor: torch.Tensor, 
                             image_grid_thw: torch.Tensor) -> Tuple[float, float, float]:
    """
    Analyze the concentration of attention weights by computing the number of connected components 
    and the ratio of the largest cluster within the top-r% attended tokens.

    Args:
        attention_tensor: Attention weight tensor of shape (seq_len,) or (batch_size, seq_len)
        image_grid_thw: Tensor representing the image grid size (T, H, W), used to infer H and W.

    Returns:
        Tuple[float, float, float]: (max_cluster_ratio, min_cluster_ratio, mean_cluster_ratio)
            - max_cluster_ratio: Ratio of the largest connected component to total top-r tokens.
            - min_cluster_ratio: Ratio of the smallest connected component.
            - mean_cluster_ratio: Average ratio across all clusters.
    """
    
    attention_array = attention_tensor.detach().cpu().numpy()

    attention_shape = image_grid_thw[1:]/2
    attention_shape = attention_shape.int()
    image_height, image_width = attention_shape[0].item(), attention_shape[1].item()
    
    # Check if the dimensions match
    expected_size = image_height * image_width
    if len(attention_array) != expected_size:
        raise ValueError(f"attention size ({len(attention_array)}) mismatch image size ({image_height}x{image_width}={expected_size})")
    
    # Reshape into a 2D matrix
    attention_matrix = attention_array.reshape(image_height, image_width)
    binary_matrix = attention_matrix.astype(int)
    
    # Use 8-connectivity (including diagonal connections) to label connected components
    # The structure defines connectivity: True means adjacent, including all 8 directions
    structure = np.array([[1, 1, 1],
                         [1, 1, 1],
                         [1, 1, 1]], dtype=bool)
    
    # Label connected components
    labeled_array, num_clusters = label(binary_matrix, structure=structure)

    cluster_sizes = np.bincount(labeled_array.ravel())[1:]  # [1:] exclude background (label 0)

    total_top_tokens = np.sum(binary_matrix)
    max_cluster_size = cluster_sizes.max() if cluster_sizes.size > 0 else 0
    max_cluster_ratio = max_cluster_size / total_top_tokens

    min_cluster_size = cluster_sizes.min() if cluster_sizes.size > 0 else 0
    min_cluster_ratio = min_cluster_size / total_top_tokens

    mean_cluster_size = np.mean(cluster_sizes) if cluster_sizes.size > 0 else 0
    mean_cluster_ratio = mean_cluster_size / total_top_tokens
    
    return max_cluster_ratio, min_cluster_ratio, mean_cluster_ratio

def analyze_multi_attention_clusters(attention_tensor, 
                                     image_grid_thw,
                                     ratios=[0.05, 0.1, 0.2, 0.3]):
    """
    Analyze the concentration of attention weights by computing the number of connected components 
    and the ratio of the largest cluster within the top-r% attended tokens.

    Args:
        attention_tensor: Attention weight tensor of shape (seq_len,) or (batch_size, seq_len)
        image_grid_thw: Tensor representing the image grid size (T, H, W)
        ratios: List of ratios (e.g., 5%, 10%) to analyze top-k attention clusters

    Returns:
        List[float]: A list of cluster ratios (max, min, mean) for each ratio in `ratios`
    """
    cluster_ratios = []

    attention_array = attention_tensor.detach().cpu().numpy()

    attention_shape = image_grid_thw[1:]/2
    attention_shape = attention_shape.int()
    image_height, image_width = attention_shape[0].item(), attention_shape[1].item()
    
    # Check if the dimensions match
    expected_size = image_height * image_width
    if len(attention_array) != expected_size:
        raise ValueError(f"attention size ({len(attention_array)}) mismatch image size ({image_height}x{image_width}={expected_size})")
    
    # Reshape into a 2D matrix
    attention_matrix = attention_array.reshape(image_height, image_width)

    for ratio in ratios:
        num_top_elements = max(1, int(len(attention_array) * ratio))
        threshold = np.partition(attention_array, -num_top_elements)[-num_top_elements]
        binary_matrix = (attention_matrix >= threshold).astype(int)
    
        # Use 8-connectivity (including diagonal connections) to label connected components
        # The structure defines connectivity: True means adjacent, including all 8 directions
        structure = np.array([[1, 1, 1],
                            [1, 1, 1],
                            [1, 1, 1]], dtype=bool)
        
        # Label connected components
        labeled_array, num_clusters = label(binary_matrix, structure=structure)

        cluster_sizes = np.bincount(labeled_array.ravel())[1:]  # [1:] exclude background (label 0)

        total_top_tokens = np.sum(binary_matrix)
        max_cluster_size = cluster_sizes.max() if cluster_sizes.size > 0 else 0
        max_cluster_ratio = max_cluster_size / total_top_tokens
        cluster_ratios.append(max_cluster_ratio)

        min_cluster_size = cluster_sizes.min() if cluster_sizes.size > 0 else 0
        min_cluster_ratio = min_cluster_size / total_top_tokens
        cluster_ratios.append(min_cluster_ratio)

        mean_cluster_size = np.mean(cluster_sizes) if cluster_sizes.size > 0 else 0
        mean_cluster_ratio = mean_cluster_size / total_top_tokens
        cluster_ratios.append(mean_cluster_ratio)
    
    return cluster_ratios

class ColbertLoss(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.ce_loss = CrossEntropyLoss()
        

    def forward(self, query_embeddings, doc_embeddings):
        """
        query_embeddings: (batch_size, num_query_tokens, dim)
        doc_embeddings: (batch_size, num_doc_tokens, dim)
        """

        scores = torch.einsum("bnd,csd->bcns", query_embeddings, doc_embeddings).max(dim=3)[0].sum(dim=2)

        # scores = torch.zeros((query_embeddings.shape[0], doc_embeddings.shape[0]), device=query_embeddings.device)
        # for i in range(query_embeddings.shape[0]):
        #     for j in range(doc_embeddings.shape[0]):
        #         # step 1 - dot product --> (s1,s2)
        #         q2d_scores = torch.matmul(query_embeddings[i], doc_embeddings[j].T)
        #         # step 2 -> max on doc  --> (s1)
        #         q_scores = torch.max(q2d_scores, dim=1)[0]
        #         # step 3 --> sum the max score --> (1)
        #         sum_q_score = torch.sum(q_scores)
        #         # step 4 --> assert is scalar
        #         scores[i, j] = sum_q_score

        # assert (scores_einsum - scores < 0.0001).all().item()

        loss_rowwise = self.ce_loss(scores, torch.arange(scores.shape[0], device=scores.device))
        # TODO: comparing between queries might not make sense since it's a sum over the length of the query
        # loss_columnwise = self.ce_loss(scores.T, torch.arange(scores.shape[1], device=scores.device))
        # loss = (loss_rowwise + loss_columnwise) / 2
        return loss_rowwise

class ColbertPairwiseCELoss(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.ce_loss = CrossEntropyLoss()

    def forward(self, query_embeddings, doc_embeddings, **kwargs):
        """
        query_embeddings: (batch_size, num_query_tokens, dim)
        doc_embeddings: (batch_size, num_doc_tokens, dim)

        Positive scores are the diagonal of the scores matrix.
        """

        # Compute the ColBERT scores
        scores = (
            torch.einsum("bnd,csd->bcns", query_embeddings, doc_embeddings).max(dim=3)[0].sum(dim=2)
        )  # (batch_size, batch_size)

        # Positive scores are the diagonal of the scores matrix.
        pos_scores = scores.diagonal()  # (batch_size,)

        # Negative score for a given query is the maximum of the scores against all all other pages.
        # NOTE: We exclude the diagonal by setting it to a very low value: since we know the maximum score is 1,
        # we can subtract 1 from the diagonal to exclude it from the maximum operation.
        neg_scores = scores - torch.eye(scores.shape[0], device=scores.device) * 1e6  # (batch_size, batch_size)
        neg_scores = neg_scores.max(dim=1)[0]  # (batch_size,)

        # Compute the loss
        # The loss is computed as the negative log of the softmax of the positive scores
        # relative to the negative scores.
        # This can be simplified to log-sum-exp of negative scores minus the positive score
        # for numerical stability.
        # torch.vstack((pos_scores, neg_scores)).T.softmax(1)[:, 0].log()*(-1)
        loss = F.softplus(neg_scores - pos_scores).mean()

        return loss, loss, torch.tensor(0.0).to(loss.device), scores

class ColbertPairwiseCETopKAttnLoss(torch.nn.Module):
    def __init__(self, lambda=0.5, top_k=0.3, **kwargs):
        super().__init__()
        self.ce_loss = CrossEntropyLoss()
        self.eps = 1e-6
        self.topk_ratio = top_k
        self.lambda = lambda

    def forward(
        self, 
        query_embeddings, 
        doc_embeddings, 
        doc_mllm_attns=None, 
        doc_mllm_attn_masks=None, 
        doc_image_masks=None,
        doc_image_grid_thws=None
        ):
        """
        query_embeddings: (batch_size, num_query_tokens, dim)
        doc_embeddings: (batch_size, num_doc_tokens, dim)

        Positive scores are the diagonal of the scores matrix.
        """

        # matching_loss
        score_einsum = torch.einsum("bnd,csd->bcns", query_embeddings, doc_embeddings)
        scores = score_einsum.max(dim=3)[0].sum(dim=2) # (batch_size, batch_size)

        pos_scores = scores.diagonal()  # (batch_size,)

        neg_scores = scores - torch.eye(scores.shape[0], device=scores.device) * 1e6  # (batch_size, batch_size)
        neg_scores = neg_scores.max(dim=1)[0]  # (batch_size,)

        matching_loss = F.softplus(neg_scores - pos_scores).mean()
        loss = matching_loss

        # attn_loss
        attn_loss = torch.tensor(0.0).to(matching_loss.device)
        token_patch_scores = score_einsum.diagonal(dim1=0, dim2=1).permute(2, 0, 1)
        # per_patch_scores = token_patch_scores.mean(dim=1)
        per_patch_scores = token_patch_scores.sum(dim=1)
        attn_cnt = 0
        for i in range(per_patch_scores.shape[0]):
            attn_patch_num = torch.sum(doc_mllm_attn_masks[i].float())
            if attn_patch_num == 0:
                continue
            attn_cnt += 1

            per_patch_score = per_patch_scores[i][doc_image_masks[i]]
            doc_mllm_attn = doc_mllm_attns[i][doc_mllm_attn_masks[i]]

            k = max(1, int(self.topk_ratio * attn_patch_num))
            _, topk_indices = torch.topk(doc_mllm_attn, k)
            high_mask = torch.zeros_like(doc_mllm_attn, dtype=torch.bool)
            high_mask[topk_indices] = True

            high_scores = per_patch_score[high_mask].mean()
            low_scores = per_patch_score[~high_mask].mean()

            attn_loss += F.softplus(low_scores - high_scores)

        if attn_cnt > 0:
            attn_loss /= attn_cnt
            loss = matching_loss + self.lambda * attn_loss

        return loss, matching_loss, attn_loss, scores

class ColbertPairwiseCECosineAttnLoss(torch.nn.Module):
    def __init__(self, lambda=0.5, **kwargs):
        super().__init__()
        self.ce_loss = CrossEntropyLoss()
        self.eps = 1e-6
        self.lambda = lambda

    def forward(
        self, 
        query_embeddings, 
        doc_embeddings, 
        doc_mllm_attns=None, 
        doc_mllm_attn_masks=None, 
        doc_image_masks=None,
        doc_image_grid_thws=None
        ):
        """
        query_embeddings: (batch_size, num_query_tokens, dim)
        doc_embeddings: (batch_size, num_doc_tokens, dim)

        Positive scores are the diagonal of the scores matrix.
        """

        # matching_loss
        score_einsum = torch.einsum("bnd,csd->bcns", query_embeddings, doc_embeddings)
        scores = score_einsum.max(dim=3)[0].sum(dim=2) # (batch_size, batch_size)

        pos_scores = scores.diagonal()  # (batch_size,)

        neg_scores = scores - torch.eye(scores.shape[0], device=scores.device) * 1e6  # (batch_size, batch_size)
        neg_scores = neg_scores.max(dim=1)[0]  # (batch_size,)

        matching_loss = F.softplus(neg_scores - pos_scores).mean()
        loss = matching_loss

        # attn_loss
        attn_loss = torch.tensor(0.0).to(matching_loss.device)
        token_patch_scores = score_einsum.diagonal(dim1=0, dim2=1).permute(2, 0, 1)
        per_patch_scores = token_patch_scores.mean(dim=1)
        attn_cnt = 0
        for i in range(per_patch_scores.shape[0]):
            attn_patch_num = torch.sum(doc_mllm_attn_masks[i].float())
            if attn_patch_num == 0:
                continue
            attn_cnt += 1

            per_patch_score = per_patch_scores[i][doc_image_masks[i]]
            doc_mllm_attn = doc_mllm_attns[i][doc_mllm_attn_masks[i]]

            # cosine similarity between per_patch_score and doc_mllm_attn
            attn_loss += (1.0 - F.cosine_similarity(per_patch_score, doc_mllm_attn, dim=0))

        if attn_cnt > 0:
            attn_loss /= attn_cnt
            loss = matching_loss + self.lambda * attn_loss

        return loss, matching_loss, attn_loss, scores

class ColbertPairwiseCEKLAttnLoss(torch.nn.Module):
    def __init__(self, lambda=0.5, **kwargs):
        super().__init__()
        self.ce_loss = CrossEntropyLoss()
        self.eps = 1e-6
        self.lambda = lambda

    def non_negative_normalize(self, scores):
        """
        Normalize scores to probability distribution.

        Args:
            scores (torch.Tensor): Input tensor of shape (num_patches,), unnormalized.

        Returns:
            torch.Tensor: Probability distribution with sum equal to 1.
        """
        min_score = scores.min()
        shifted_scores = scores - min_score
        sum_shifted = shifted_scores.sum() + self.eps
        probs = shifted_scores / sum_shifted
        
        return probs


    def forward(
        self, 
        query_embeddings, 
        doc_embeddings, 
        doc_mllm_attns=None, 
        doc_mllm_attn_masks=None, 
        doc_image_masks=None,
        doc_image_grid_thws=None
        ):
        """
        query_embeddings: (batch_size, num_query_tokens, dim)
        doc_embeddings: (batch_size, num_doc_tokens, dim)

        Positive scores are the diagonal of the scores matrix.
        """

        # matching_loss
        score_einsum = torch.einsum("bnd,csd->bcns", query_embeddings, doc_embeddings)
        scores = score_einsum.max(dim=3)[0].sum(dim=2) # (batch_size, batch_size)

        pos_scores = scores.diagonal()  # (batch_size,)

        neg_scores = scores - torch.eye(scores.shape[0], device=scores.device) * 1e6  # (batch_size, batch_size)
        neg_scores = neg_scores.max(dim=1)[0]  # (batch_size,)

        matching_loss = F.softplus(neg_scores - pos_scores).mean()
        loss = matching_loss

        # attn_loss
        attn_loss = torch.tensor(0.0).to(matching_loss.device)
        token_patch_scores = score_einsum.diagonal(dim1=0, dim2=1).permute(2, 0, 1)
        per_patch_scores = token_patch_scores.mean(dim=1)
        attn_cnt = 0
        for i in range(per_patch_scores.shape[0]):
            attn_patch_num = torch.sum(doc_mllm_attn_masks[i].float())
            if attn_patch_num == 0:
                continue
            attn_cnt += 1

            per_patch_score = per_patch_scores[i][doc_image_masks[i]]
            doc_mllm_attn = doc_mllm_attns[i][doc_mllm_attn_masks[i]]

            # kl-divergence between per_patch_score and doc_mllm_attn
            attn_loss += F.kl_div(self.non_negative_normalize(per_patch_score), self.non_negative_normalize(doc_mllm_attn))

        if attn_cnt > 0:
            attn_loss /= attn_cnt
            loss = matching_loss + self.lambda * attn_loss

        return loss, matching_loss, attn_loss, scores


class ColbertPairwiseNegativeCELoss(torch.nn.Module):
    def __init__(self, in_batch_term=False):
        super().__init__()
        self.ce_loss = CrossEntropyLoss()
        self.in_batch_term = in_batch_term

    def forward(self, query_embeddings, doc_embeddings, neg_doc_embeddings):
        """
        query_embeddings: (batch_size, num_query_tokens, dim)
        doc_embeddings: (batch_size, num_doc_tokens, dim)
        neg_doc_embeddings: (batch_size, num_neg_doc_tokens, dim)
        """

        # Compute the ColBERT scores
        pos_scores = torch.einsum("bnd,bsd->bns", query_embeddings, doc_embeddings).max(dim=2)[0].sum(dim=1)
        neg_scores = torch.einsum("bnd,bsd->bns", query_embeddings, neg_doc_embeddings).max(dim=2)[0].sum(dim=1)

        loss = F.softplus(neg_scores - pos_scores).mean()

        if self.in_batch_term:
            scores = (
                torch.einsum("bnd,csd->bcns", query_embeddings, doc_embeddings).max(dim=3)[0].sum(dim=2)
            )  # (batch_size, batch_size)

            # Positive scores are the diagonal of the scores matrix.
            pos_scores = scores.diagonal()  # (batch_size,)
            neg_scores = scores - torch.eye(scores.shape[0], device=scores.device) * 1e6  # (batch_size, batch_size)
            neg_scores = neg_scores.max(dim=1)[0]  # (batch_size,)

            loss += F.softplus(neg_scores - pos_scores).mean()

        return loss / 2
