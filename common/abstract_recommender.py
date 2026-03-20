import os
import numpy as np
import torch
import torch.nn as nn


class AbstractRecommender(nn.Module):
    def pre_epoch_processing(self):
        pass

    def post_epoch_processing(self):
        pass

    def calculate_loss(self, interaction):
        raise NotImplementedError

    def predict(self, interaction):

        raise NotImplementedError

    def full_sort_predict(self, interaction):

        raise NotImplementedError

    def __str__(self):

        model_parameters = self.parameters()
        params = sum([np.prod(p.size()) for p in model_parameters])
        return super().__str__() + '\nTrainable parameters: {}'.format(params)


class GeneralRecommender(AbstractRecommender):

    def __init__(self, config, dataloader):
        super(GeneralRecommender, self).__init__()

        self.USER_ID = config['USER_ID_FIELD']
        self.ITEM_ID = config['ITEM_ID_FIELD']
        self.NEG_ITEM_ID = config['NEG_PREFIX'] + self.ITEM_ID
        self.n_users = dataloader.dataset.get_user_num()
        self.n_items = dataloader.dataset.get_item_num()

        self.batch_size = config['train_batch_size']
        self.device = config['device']

        self.visual_features, self.text_features = None, None
        if not config['end2end'] and config['is_multimodal_model']:
            dataset_path = os.path.abspath(config['data_path'] + config['dataset'])
            visual_features_file_path = os.path.join(dataset_path, config['vision_feature_file'])
            text_features_file_path = os.path.join(dataset_path, config['textext_featuresure_file'])
            if os.path.isfile(visual_features_file_path):
                self.visual_features = torch.from_numpy(np.load(visual_features_file_path, allow_pickle=True)).type(torch.FloatTensor).to(
                    self.device)
            if os.path.isfile(text_features_file_path):
                self.text_features = torch.from_numpy(np.load(text_features_file_path, allow_pickle=True)).type(torch.FloatTensor).to(
                    self.device)

            assert self.visual_features is not None or self.text_features is not None, 'Features all NONE'
