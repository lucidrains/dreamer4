import pytest
param = pytest.mark.parametrize
import torch
from einops import rearrange

def exists(v):
    return v is not None

@param('pred_orig_latent', (False, True))
@param('grouped_query_attn', (False, True))
@param('dynamics_with_video_input', (False, True))
@param('prob_shortcut_train', (None, 1., 0.))
@param('add_task_embeds', (False, True))
@param('num_spatial_tokens', (2, 8))
@param('signal_and_step_passed_in', (False, True))
@param('condition_on_actions', (False, True))
@param('add_reward_embed_to_agent_token', (False, True))
@param('add_state_pred_head', (False, True))
@param('use_time_cache', (False, True))
@param('var_len', (False, True))
@param('time_attention_use_pope', (False, True))
@param('with_latent_ar_in_dynamics', (False, True))
@param('with_latent_ar_action_conditioned', (False, True))
@param('predict_terminals', (False, True))
def test_e2e(
    pred_orig_latent,
    grouped_query_attn,
    dynamics_with_video_input,
    prob_shortcut_train,
    add_task_embeds,
    num_spatial_tokens,
    signal_and_step_passed_in,
    condition_on_actions,
    add_reward_embed_to_agent_token,
    add_state_pred_head,
    use_time_cache,
    var_len,
    time_attention_use_pope,
    with_latent_ar_in_dynamics,
    with_latent_ar_action_conditioned,
    predict_terminals
):
    from dreamer4.dreamer4 import VideoTokenizer, DynamicsWorldModel

    tokenizer = VideoTokenizer(
        16,
        encoder_depth = 1,
        decoder_depth = 1,
        time_block_every = 1,
        dim_latent = 16,
        patch_size = 16,
        attn_dim_head = 8,
        num_latent_tokens = 4,
        encoder_add_decorr_aux_loss = True,
        decorr_sample_frac = 1.,
        time_attention_use_pope = time_attention_use_pope
    )

    video = torch.randn(2, 3, 4, 32, 32)

    loss = tokenizer(video)
    assert loss.numel() == 1

    latents = tokenizer(video, return_latents = True)
    assert latents.shape[-1] == 16

    recon = tokenizer.decode(latents, 32, 32)
    assert recon.shape == video.shape

    query_heads, heads = (16, 4) if grouped_query_attn else (8, 8)

    dynamics = DynamicsWorldModel(
        dim = 16,
        video_tokenizer = tokenizer,
        dim_latent = 16,
        max_steps = 64,
        num_tasks = 2,
        num_latent_tokens = 4,
        depth = 1,
        num_spatial_tokens = num_spatial_tokens,
        pred_orig_latent = pred_orig_latent,
        num_discrete_actions = 4,
        attn_dim_head = 8,
        attn_heads = heads,
        attn_kwargs = dict(
            query_heads = query_heads,
        ),
        prob_shortcut_train = prob_shortcut_train,
        add_reward_embed_to_agent_token = add_reward_embed_to_agent_token,
        add_state_pred_head = add_state_pred_head,
        agent_predicts_state = add_state_pred_head,
        time_block_every = 1,
        time_attention_use_pope = time_attention_use_pope,
        latent_ar = with_latent_ar_in_dynamics,
        latent_ar_action_conditioned = with_latent_ar_action_conditioned,
        latent_ar_layer = 0 if with_latent_ar_in_dynamics else None,
        latent_ar_loss_weight = 1. if with_latent_ar_in_dynamics else 0.,
        latent_ar_sigreg_loss_weight = 0.05 if with_latent_ar_in_dynamics else 0.,
        latent_ar_sigreg_loss_kwargs = dict(num_slices = 2) if with_latent_ar_in_dynamics else None,
        predict_terminals = predict_terminals
    )

    signal_levels = step_sizes_log2 = None

    if signal_and_step_passed_in:
        signal_levels = torch.randint(0, 32, (2, 4))
        step_sizes_log2 = torch.randint(1, 5, (2,))

    if dynamics_with_video_input:
        dynamics_input = dict(video = video)
    else:
        dynamics_input = dict(latents = latents)

    tasks = None
    if add_task_embeds:
        tasks = torch.randint(0, 2, (2,))

    actions = None
    if condition_on_actions:
        actions = torch.randint(0, 4, (2, 3, 1))

    lens = None
    if var_len:
        lens = torch.randint(1, 4, (2,))

    terminals = None
    if predict_terminals:
        terminals = (torch.randn(2) > 0.).bool()

    flow_loss = dynamics(
        **dynamics_input,
        lens = lens,
        tasks = tasks,
        terminals = terminals,
        signal_levels = signal_levels,
        step_sizes_log2 = step_sizes_log2,
        discrete_actions = actions,
        add_autoregressive_action_loss = True
    )

    assert flow_loss.numel() == 1

    # generating

    generations = dynamics.generate(
        time_steps = 10,
        image_height = 32,
        image_width = 32,
        batch_size = 2,
        return_rewards_per_frame = True,
        return_terminals = predict_terminals,
        use_time_cache = use_time_cache
    )

    video_batch, video_channels, video_time, video_height, video_width = generations.video.shape
    assert video_batch == 2
    assert video_channels == 3
    assert video_time <= 10
    assert (video_height, video_width) == (32, 32)

    reward_batch, reward_time = generations.rewards.shape
    assert reward_batch == 2
    assert reward_time <= 10

    # rl

    rewards = torch.randn((2, 4)) * 100.

    flow_loss = dynamics(
        **dynamics_input,
        tasks = tasks,
        rewards = rewards
    )

def test_symexp_two_hot():
    import torch
    from dreamer4.dreamer4 import SymExpTwoHot

    two_hot_encoder = SymExpTwoHot(
        (-3., 3.),
        num_bins = 20,
        learned_embedding = True,
        dim_embed = 512
    )

    values = torch.randn((10))

    two_hot_encoded = two_hot_encoder(values)
    recon_values = two_hot_encoder.bins_to_scalar_value(two_hot_encoded, normalize = False)

    assert torch.allclose(recon_values, values, atol = 1e-6)

    reward_embeds = two_hot_encoder.embed(two_hot_encoded)
    assert reward_embeds.shape == (10, 512)

def test_hl_gauss_reward_encoder():
    import torch
    from dreamer4.dreamer4 import HLGaussRewardEncoder

    encoder = HLGaussRewardEncoder(
        (-3., 3.),
        num_bins = 20,
        learned_embedding = True,
        dim_embed = 512
    )

    values = torch.randn((10)).clamp(-3., 3.)

    probs = encoder(values)
    recon_values = encoder.bins_to_scalar_value(probs, normalize = False)
    empty_probs = encoder(values.new_empty(2, 0))

    assert probs.shape == (10, 20)
    assert empty_probs.shape == (2, 0, 20)
    assert recon_values.shape == values.shape
    assert recon_values.amin() >= -3.
    assert recon_values.amax() <= 3.

    reward_embeds = encoder.embed(probs)
    assert reward_embeds.shape == (10, 512)

def test_dynamics_world_model_defaults_to_hl_gauss_reward_encoder():
    from dreamer4.dreamer4 import DynamicsWorldModel, HLGaussRewardEncoder, SymExpTwoHot

    dynamics = DynamicsWorldModel(
        dim = 16,
        dim_latent = 8,
        num_latent_tokens = 4,
        depth = 1,
        reward_encoder_kwargs = dict(num_bins = 20),
        value_encoder_kwargs = dict(num_bins = 32),
    )

    assert isinstance(dynamics.reward_encoder, HLGaussRewardEncoder)
    assert isinstance(dynamics.value_encoder, HLGaussRewardEncoder)
    assert dynamics.reward_encoder.num_bins == 20
    assert dynamics.value_encoder.num_bins == 32

    dynamics = DynamicsWorldModel(
        dim = 16,
        dim_latent = 8,
        num_latent_tokens = 4,
        depth = 1,
        reward_encoder_type = 'symexp_two_hot',
    )

    assert isinstance(dynamics.reward_encoder, SymExpTwoHot)

@pytest.mark.skipif(not torch.cuda.is_available(), reason = 'no cuda')
@param('causal', (False, True))
@param('softclamp_value', (50., None))
@param('num_agent_tokens', (0, 1))
@param('causal_block_size', (1, 8))
@param('block_size_per_special', (1, 8))
@param('special_attend_only_itself', (False, True))
def test_attend_factory(
    causal,
    softclamp_value,
    num_agent_tokens,
    causal_block_size,
    block_size_per_special,
    special_attend_only_itself
):

    from dreamer4.dreamer4 import get_attend_fn

    q = torch.randn(1, 8, 1024, 512).cuda()
    k = torch.randn(1, 4, 1024, 512).cuda()
    v = torch.randn(1, 4, 1024, 512).cuda()

    attend_kwargs = dict(
        seq_len = 1024,
        k_seq_len = 1024,
        causal = causal,
        causal_block_size = causal_block_size,
        softclamp_value = softclamp_value,
        device = q.device,
        num_agent_tokens = num_agent_tokens,
        block_size_per_special = block_size_per_special,
        special_attend_only_itself = special_attend_only_itself
    )

    attend = get_attend_fn(True, **attend_kwargs)
    flex_out = attend(q, k, v)

    attend = get_attend_fn(False, **attend_kwargs)
    out = attend(q, k, v)

    assert torch.allclose(flex_out, out, atol = 1e-6)

def test_action_with_world_model():
    from dreamer4.dreamer4 import VideoTokenizer, DynamicsWorldModel

    tokenizer = VideoTokenizer(
        512,
        dim_latent = 8,
        patch_size = 16,
        encoder_depth = 1,
        decoder_depth = 1,
        time_block_every = 1,
        attn_heads = 2,
        image_height = 32,
        image_width = 32,
        attn_kwargs = dict(
            query_heads = 16
        )
    )

    dynamics = DynamicsWorldModel(
        512,
        num_agents = 1,
        video_tokenizer = tokenizer,
        dim_latent = 8,
        depth = 1,
        time_block_every = 1,
        num_discrete_actions = 4,
        reward_encoder_kwargs = dict(num_bins = 20),
        value_encoder_kwargs = dict(num_bins = 32)
    )

    rewards = torch.randn(1, 4)
    discrete_actions = torch.randint(0, 4, (1, 4, 1))

    gen = dynamics.generate(
        16,
        batch_size = 4,
        return_rewards_per_frame = True,
        return_agent_actions = True,
        return_log_probs_and_values = True
    )

    assert gen.video.shape == (4, 3, 16, 32, 32)
    assert gen.rewards.shape == (4, 16)

    discrete_actions, continuous_actions = gen.actions

    assert discrete_actions.shape == (4, 16, 1)
    assert continuous_actions is None or continuous_actions.numel() == 0

    discrete_log_probs, _ = gen.log_probs

    assert discrete_log_probs.shape == (4, 16, 1)
    assert gen.values.shape == (4, 16)

    # take a reinforcement learning step

    actor_loss, critic_loss = dynamics.learn_from_experience(gen)

    actor_loss.backward(retain_graph = True)
    critic_loss.backward()

def test_action_embedder():
    from dreamer4.dreamer4 import ActionEmbedder

    # 1 discrete action with 4 choices

    embedder = ActionEmbedder(
        512,
        num_discrete_actions = 4
    )

    actions = torch.randint(0, 4, (2, 3, 1))
    action_embed = embedder(discrete_actions = actions)

    assert action_embed.shape == (2, 3, 512)

    # 2 discrete actions with 4 choices each

    embedder = ActionEmbedder(
        512,
        num_discrete_actions = (4, 4)
    )

    actions = torch.randint(0, 4, (2, 3, 2))
    action_embed = embedder(discrete_actions = actions)

    assert action_embed.shape == (2, 3, 512)

    # picking out only the second discrete action

    actions = torch.randint(0, 4, (2, 3, 1))
    action_embed = embedder(discrete_actions = actions, discrete_action_types = 1)

    assert action_embed.shape == (2, 3, 512)

    # 2 continuous actions

    embedder = ActionEmbedder(
        512,
        num_continuous_actions = 2,
        continuous_norm_stats = ((0., 2.), (1., 1.)) # (mean, std) for normalizing each action
    )

    actions = torch.randn((2, 3, 2))
    action_embed = embedder(continuous_actions = actions)

    assert action_embed.shape == (2, 3, 512)

    # 2 discrete actions with 4 choices each and 2 continuous actions

    embedder = ActionEmbedder(
        512,
        num_discrete_actions = (4, 4),
        num_continuous_actions = 2
    )

    discrete_actions = torch.randint(0, 4, (2, 3, 2))
    continuous_actions = torch.randn(2, 3, 2)

    action_embed = embedder(discrete_actions = discrete_actions, continuous_actions = continuous_actions)
    assert action_embed.shape == (2, 3, 512)

    # picking out one discrete and one continuous

    discrete_actions = torch.randint(0, 4, (2, 3, 1))
    continuous_actions = torch.randn(2, 3, 1)

    action_embed = embedder(discrete_actions = discrete_actions, continuous_actions = continuous_actions, discrete_action_types = 1, continuous_action_types = 0)

    assert action_embed.shape == (2, 3, 512)

    # unembed

    embedder = ActionEmbedder(
        512,
        num_discrete_actions = (4, 4),
        num_continuous_actions = 2,
        can_unembed = True
    )

    discrete_actions = torch.randint(0, 4, (2, 3, 2))
    continuous_actions = torch.rand(2, 3, 2) # within beta support of (0, 1)

    action_embed = embedder(discrete_actions = discrete_actions, continuous_actions = continuous_actions)

    discrete_logits, continuous_mean_log_var = embedder.unembed(action_embed)

    assert discrete_logits.shape == (2, 3, 8)
    assert continuous_mean_log_var.shape == (2, 3, 2, 2)

    # test kl div

    discrete_logits_tgt, continuous_mean_log_var_tgt = embedder.unembed(action_embed)

    discrete_kl_div, continuous_kl_div = embedder.kl_div((discrete_logits, continuous_mean_log_var), (discrete_logits_tgt, continuous_mean_log_var_tgt))

    assert discrete_kl_div.shape == (2, 3)
    assert continuous_kl_div.shape == (2, 3)

    # return discrete split by number of actions

    discrete_logits, continuous_mean_log_var = embedder.unembed(action_embed, return_split_discrete = True)
    assert discrete_logits[0].shape == discrete_logits[1].shape == (2, 3, 4)

    # unembed subset of actions

    discrete_logits, continuous_mean_log_var = embedder.unembed(action_embed, discrete_action_types = 1, continuous_action_types = 0)

    assert discrete_logits.shape == (2, 3, 4)
    assert continuous_mean_log_var.shape == (2, 3, 1, 2)

    # sample actions

    sampled_discrete_actions, sampled_continuous_actions = embedder.sample(action_embed, discrete_action_types = 1, continuous_action_types = 0)

    assert sampled_discrete_actions.shape == (2, 3, 1)
    assert sampled_continuous_actions.shape == (2, 3, 1)

    # log probs

    assert discrete_logits.shape == (2, 3, 4)
    assert continuous_mean_log_var.shape == (2, 3, 1, 2)

    discrete_log_probs, continuous_log_probs = embedder.log_probs(
        action_embed,
        discrete_targets = discrete_actions,
        continuous_targets = continuous_actions,
        parallel_discrete_calc = False
    )

    assert discrete_log_probs.shape == (2, 3, 2)
    assert continuous_log_probs.shape == (2, 3, 2)

    _, (discrete_entropies, continuous_entropies) = embedder.log_probs(
        action_embed,
        discrete_targets = discrete_actions,
        continuous_targets = continuous_actions,
        parallel_discrete_calc = True,
        return_entropies = True
    )

    assert discrete_entropies.shape == (2, 3, 2)
    assert continuous_entropies.shape == (2, 3, 2)

    parallel_discrete_log_probs, _ = embedder.log_probs(
        action_embed,
        discrete_targets = discrete_actions,
        continuous_targets = continuous_actions,
        parallel_discrete_calc = True
    )

    assert torch.allclose(discrete_log_probs, parallel_discrete_log_probs, atol = 1e-5)

    # 0 discrete actions

    embedder = ActionEmbedder(
        512,
        num_discrete_actions = 0,
        num_continuous_actions = 2,
        can_unembed = True
    )

    continuous_actions = torch.randn(2, 3, 2)
    action_embed = embedder(continuous_actions = continuous_actions)

    assert action_embed.shape == (2, 3, 512)

    discrete_logits, continuous_mean_log_var = embedder.unembed(action_embed)

    assert discrete_logits is None
    assert continuous_mean_log_var.shape == (2, 3, 2, 2)

    sampled_discrete, sampled_continuous = embedder.sample(action_embed)

    assert sampled_discrete is None
    assert sampled_continuous.shape == (2, 3, 2)

def test_action_embedder_continuous_action_types_with_norm_stats():
    from dreamer4.dreamer4 import ActionEmbedder

    embedder = ActionEmbedder(
        512,
        num_continuous_actions = 2,
        continuous_norm_stats = ((0., 2.), (1., 1.)),
        can_unembed = True
    )

    continuous_actions = torch.randn(2, 3, 2)

    _, all_embeds = embedder(continuous_actions = continuous_actions, return_sum_pooled_embeds = False)

    # picking out only the second continuous action should use its own norm stats

    _, second_embeds = embedder(continuous_actions = continuous_actions[..., 1:], continuous_action_types = 1, return_sum_pooled_embeds = False)

    assert second_embeds.shape == (2, 3, 1, 512)
    assert torch.allclose(second_embeds, all_embeds[..., 1:, :], atol = 1e-6)

    # same when passed in a different order

    _, reordered_embeds = embedder(continuous_actions = continuous_actions.flip(dims = (-1,)), continuous_action_types = (1, 0), return_sum_pooled_embeds = False)

    assert torch.allclose(reordered_embeds.flip(dims = (-2,)), all_embeds, atol = 1e-6)

    # sampling a subset

    action_embed = torch.randn(2, 3, 512)

    _, sampled_continuous = embedder.sample(action_embed, continuous_action_types = 1)

    assert sampled_continuous.shape == (2, 3, 1)

def test_mtp():
    from dreamer4.dreamer4 import create_multi_token_prediction_targets

    rewards = torch.randn(3, 16) # (b t)

    reward_targets, mask = create_multi_token_prediction_targets(rewards, 3) # say three token lookahead

    assert reward_targets.shape == (3, 16, 3)
    assert mask.shape == (3, 16, 3)

    actions = torch.randint(0, 10, (3, 16, 2))
    action_targets, mask = create_multi_token_prediction_targets(actions, 3)

    assert action_targets.shape == (3, 16, 3, 2)
    assert mask.shape == (3, 16, 3)

    from dreamer4.dreamer4 import ActionEmbedder

    embedder = ActionEmbedder(
        512,
        num_discrete_actions = (4, 4),
        num_continuous_actions = 2,
        can_unembed = True,
        num_unembed_preds = 8
    )

    discrete_actions = torch.randint(0, 4, (2, 3, 2))
    continuous_actions = torch.randn(2, 3, 2)

    action_embed = torch.randn(2, 16, 512)
    discrete_logits, continuous_logits = embedder.unembed(action_embed)

    assert discrete_logits.shape == (8, 2, 16, 8)

    discrete_logits, continuous_logits = embedder.unembed(action_embed, pred_head_index = 0)

    assert discrete_logits.shape == (2, 16, 8)

def test_loss_normalizer():
    from torch import cat
    from dreamer4.dreamer4 import LossNormalizer

    loss_normalizer = LossNormalizer(4, beta = 0.)

    losses = torch.rand(4)

    _ = loss_normalizer(losses)
    normed_losses = loss_normalizer(losses)

    assert (normed_losses == 1.).all()

def test_tokenizer_trainer():
    from dreamer4.trainers import VideoTokenizerTrainer
    from dreamer4.dreamer4 import VideoTokenizer
    from torch.utils.data import Dataset

    class MockDataset(Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, idx):
            return dict(
                video = torch.randn(3, 2, 64, 64),
                time_lens = 2
            )

    dataset = MockDataset()

    tokenizer = VideoTokenizer(
        16,
        encoder_depth = 1,
        decoder_depth = 1,
        time_block_every = 1,
        dim_latent = 16,
        patch_size = 32,
        attn_dim_head = 16,
        num_latent_tokens = 4
    )

    trainer = VideoTokenizerTrainer(
        tokenizer,
        dataset = dataset,
        num_train_steps = 1,
        batch_size = 1,
        cpu = True,
        max_grad_norm = 0.5
    )

    trainer()

def test_tokenizer_trainer_with_replay_buffer(tmp_path):
    from dreamer4.trainers import VideoTokenizerTrainer, VideoDatasetFromReplayBuffer
    from dreamer4.dreamer4 import VideoTokenizer, Experience

    time = 4
    batch = 5

    exp = Experience(
        latents = torch.randn(batch, time, 16),
        video = torch.randn(batch, time, 3, 32, 32),
        lens = torch.full((batch,), time)
    )

    buffer = Experience.create_memmap_replay_buffer(
        exp,
        str(tmp_path / 'buffer'),
        max_episodes = 10,
        max_timesteps = time,
        overwrite = True,
        circular = True
    )

    exp.add_to_memmap_buffer(buffer)

    dataset = VideoDatasetFromReplayBuffer(buffer, image_size = 64)

    tokenizer = VideoTokenizer(
        16,
        encoder_depth = 1,
        decoder_depth = 1,
        time_block_every = 1,
        dim_latent = 16,
        patch_size = 16,
        attn_dim_head = 16,
        num_latent_tokens = 4
    )

    trainer = VideoTokenizerTrainer(
        tokenizer,
        dataset = dataset,
        num_train_steps = 1,
        batch_size = 2,
        cpu = True,
        max_grad_norm = 0.5
    )

    trainer()

@param('with_actions', (True, False))
@param('with_rewards', (True, False))
@param('self_flow', (True, False))
def test_bc_trainer(
    with_actions,
    with_rewards,
    self_flow
):
    from dreamer4.trainers import BehaviorCloneTrainer
    from dreamer4.dreamer4 import DynamicsWorldModel, VideoTokenizer

    from torch.utils.data import Dataset

    class MockDataset(Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, idx):
            state = torch.randn(3, 2, 64, 64)

            pkg = dict(video = state)

            if with_actions:
                pkg.update(discrete_actions = torch.randint(0, 4, (2, 1)))

            if with_rewards:
                pkg.update(rewards = torch.randn(2,))

            return pkg

    dataset = MockDataset()

    tokenizer = VideoTokenizer(
        16,
        encoder_depth = 1,
        decoder_depth = 1,
        time_block_every = 1,
        dim_latent = 16,
        patch_size = 32,
        attn_dim_head = 16,
        num_latent_tokens = 1
    )

    world_model = DynamicsWorldModel(
        video_tokenizer = tokenizer,
        dim = 16,
        dim_latent = 16,
        max_steps = 64,
        num_tasks = 4,
        num_latent_tokens = 1,
        depth = 4,
        time_block_every = 1,
        num_spatial_tokens = 1,
        pred_orig_latent = True,
        num_discrete_actions = 4,
        attn_dim_head = 16,
        prob_shortcut_train = 0.9,
    )

    trainer = BehaviorCloneTrainer(
        world_model,
        dataset = dataset,
        batch_size = 1,
        num_train_steps = 1,
        log_video = False,
        cpu = True,
        self_flow = self_flow,
        self_flow_student_layer = -3,
        self_flow_layer = -1,
        self_flow_loss_weight = 1.0
    )

    trainer()

def test_latent_ar_action_conditioned_without_actions():
    # an action conditioned world model can still be trained on video alone, the latent AR conditions on zeros

    from dreamer4.dreamer4 import DynamicsWorldModel

    world_model = DynamicsWorldModel(
        dim = 32,
        dim_latent = 16,
        num_latent_tokens = 1,
        num_spatial_tokens = 4,
        depth = 2,
        max_steps = 16,
        num_discrete_actions = 4,
        latent_ar = True,
        latent_ar_action_conditioned = True,
        latent_ar_layer = 0,
        latent_ar_loss_weight = 1.,
    )

    latents = torch.randn(2, 5, 1, 16).tanh()
    loss = world_model(latents = latents)

    assert loss.numel() == 1
    assert torch.isfinite(loss)

def test_dream_trainer():
    from dreamer4.dreamer4 import DynamicsWorldModel

    world_model = DynamicsWorldModel(
        dim = 16,
        dim_latent = 16,
        max_steps = 64,
        num_tasks = 4,
        num_latent_tokens = 1,
        depth = 4,
        time_block_every = 1,
        num_spatial_tokens = 1,
        pred_orig_latent = True,
        num_discrete_actions = 4,
        attn_dim_head = 16,
        prob_shortcut_train = 0.9
    )

    # training from self-generations (dreams)

    from dreamer4.trainers import DreamTrainer

    dream_trainer = DreamTrainer(
        world_model,
        batch_size = 2,
        num_train_steps = 1,
        cpu = True,
    )

    dream_trainer()

def test_cache_generate():
    from dreamer4.dreamer4 import DynamicsWorldModel

    dynamics = DynamicsWorldModel(
        dim = 16,
        dim_latent = 16,
        max_steps = 64,
        num_tasks = 4,
        num_latent_tokens = 4,
        depth = 1,
        time_block_every = 1,
        num_spatial_tokens = 1,
        pred_orig_latent = True,
        num_discrete_actions = 4,
        attn_dim_head = 16,
        prob_shortcut_train = 0.9
    )

    generated, time_cache = dynamics.generate(1, return_time_cache = True)
    generated, time_cache = dynamics.generate(1, time_cache = time_cache, return_time_cache = True)
    generated, time_cache = dynamics.generate(1, time_cache = time_cache, return_time_cache = True)

@param('vectorized', (False, True))
@param('objective, pmpo_use_magnitude_weighted_global_mean', (
    ('ppo', True),
    ('pmpo', True),
    ('pmpo', False),
    ('spo', True)
))
@param('env_can_terminate', (False, True))
@param('env_can_truncate', (False, True))
@param('store_agent_embed', (False, True))
@param('predict_terminals', (False, True))
@param('actor_spr', (False, True))
def test_online_rl(
    vectorized,
    objective,
    pmpo_use_magnitude_weighted_global_mean,
    env_can_terminate,
    env_can_truncate,
    store_agent_embed,
    predict_terminals,
    actor_spr
):
    from dreamer4.dreamer4 import DynamicsWorldModel, VideoTokenizer

    tokenizer = VideoTokenizer(
        16,
        encoder_depth = 1,
        decoder_depth = 1,
        time_block_every = 1,
        dim_latent = 16,
        patch_size = 32,
        attn_dim_head = 16,
        num_latent_tokens = 1,
        image_height = 32,
        image_width = 32,
    )

    world_model_and_policy = DynamicsWorldModel(
        video_tokenizer = tokenizer,
        dim = 16,
        dim_latent = 16,
        max_steps = 64,
        num_tasks = 4,
        num_latent_tokens = 1,
        depth = 4,
        time_block_every = 1,
        num_spatial_tokens = 1,
        pred_orig_latent = True,
        num_discrete_actions = 4,
        attn_dim_head = 16,
        prob_shortcut_train = 0.9,
        actor_spr = actor_spr
    )

    from dreamer4.mocks import MockEnv
    from dreamer4.dreamer4 import combine_experiences

    mock_env = MockEnv(
        (32, 32),
        vectorized = vectorized,
        num_envs = 4,
        terminate_after_step = 2 if env_can_terminate else None,
        can_truncate = env_can_truncate,
        rand_terminate_prob = 0.1
    )

    # manually

    dream_experience = world_model_and_policy.generate(10, batch_size = 1, store_agent_embed = store_agent_embed, return_terminals = predict_terminals, return_for_policy_optimization = True)

    one_experience = world_model_and_policy.interact_with_env(mock_env, max_timesteps = 8, env_is_vectorized = vectorized, store_agent_embed = store_agent_embed)
    another_experience = world_model_and_policy.interact_with_env(mock_env, max_timesteps = 16, env_is_vectorized = vectorized, store_agent_embed = store_agent_embed)

    combined_experience = combine_experiences([dream_experience, one_experience, another_experience])

    # quick test moving the experience to different devices

    if torch.cuda.is_available():
        combined_experience = combined_experience.to(torch.device('cuda'))
        combined_experience = combined_experience.to(world_model_and_policy.device)

    if store_agent_embed:
        assert exists(combined_experience.agent_embed)

    actor_loss, critic_loss = world_model_and_policy.learn_from_experience(combined_experience, objective = objective, pmpo_use_magnitude_weighted_global_mean = pmpo_use_magnitude_weighted_global_mean)

    actor_loss.backward()
    critic_loss.backward()

    # with trainer

    from dreamer4.trainers import SimTrainer

    trainer = SimTrainer(
        world_model_and_policy,
        batch_size = 4,
        cpu = True
    )

    trainer(mock_env, num_episodes = 2, env_is_vectorized = vectorized)

@param('num_video_views', (1, 2))
def test_proprioception(
    num_video_views
):
    from dreamer4.dreamer4 import VideoTokenizer, DynamicsWorldModel

    tokenizer = VideoTokenizer(
        512,
        dim_latent = 32,
        patch_size = 32,
        encoder_depth = 2,
        decoder_depth = 2,
        time_block_every = 2,
        attn_heads = 8,
        image_height = 256,
        image_width = 256,
        attn_kwargs = dict(
            query_heads = 16
        )
    )

    dynamics = DynamicsWorldModel(
        512,
        num_agents = 1,
        video_tokenizer = tokenizer,
        dim_latent = 8,
        dim_proprio = 21,
        num_tasks = 2,
        num_video_views = num_video_views,
        num_discrete_actions = 4
    )

    if num_video_views > 1:
        video_shape = (2, num_video_views, 3, 4, 32, 32)
    else:
        video_shape = (2, 3, 4, 32, 32)

    video = torch.randn(*video_shape)
    rewards = torch.randn(2, 10)
    proprio = torch.randn(2, 10, 21)
    discrete_actions = torch.randint(0, 4, (2, 10, 1))
    tasks = torch.randint(0, 4, (2,))

    loss = dynamics(
        video = video,
        rewards = rewards,
        tasks = tasks,
        proprio = proprio,
        discrete_actions = discrete_actions
    )

    loss.backward()

    generations = dynamics.generate(
        10,
        batch_size = 2,
        return_decoded_video = True
    )

    assert exists(generations.proprio)
    assert generations.video.shape == video_shape

def test_epo():
    from dreamer4.dreamer4 import VideoTokenizer, DynamicsWorldModel

    tokenizer = VideoTokenizer(
        512,
        dim_latent = 32,
        patch_size = 32,
        encoder_depth = 2,
        decoder_depth = 2,
        time_block_every = 2,
        attn_heads = 8,
        image_height = 256,
        image_width = 256,
        attn_kwargs = dict(
            query_heads = 16
        )
    )

    dynamics = DynamicsWorldModel(
        512,
        num_agents = 1,
        video_tokenizer = tokenizer,
        dim_latent = 32,
        dim_proprio = 21,
        num_tasks = 4,
        num_latent_genes = 16,
        num_discrete_actions = 4
    )

    fitness = torch.randn(16,)
    dynamics.evolve_(fitness)

def test_cache_token_count():
    from dreamer4 import AxialSpaceTimeTransformer

    model = AxialSpaceTimeTransformer(
        dim = 32,
        depth = 4,
        attn_heads = 4,
        attn_dim_head = 8,
        time_block_every = 2,
        num_special_spatial_tokens = 0,
        rnn_time = False,
        value_residual = False,
        use_attn_pool = False
    )

    #first pass: no cache, two timesteps
    x=torch.randn(1,2,3,32)
    _, cache = model(x, return_intermediates=True)
    assert cache.token_count == 2

    #second pass: full context+cache
    x2 = torch.randn(1,3,3,32)
    _, cache2 = model(x2, cache = cache, return_intermediates = True)
    assert cache2.token_count == 3

def test_images_to_video_tokenizer():
    import torch
    from dreamer4 import VideoTokenizer, DynamicsWorldModel, AxialSpaceTimeTransformer

    tokenizer = VideoTokenizer(
        dim = 512,
        dim_latent = 32,
        patch_size = 32,
        image_height = 256,
        image_width = 256,
        encoder_add_decorr_aux_loss = True
    )

    images = torch.randn(2, 3, 256, 256)
    loss, (losses, recon_images) = tokenizer(images, return_intermediates = True)
    loss.backward()

    assert images.shape == recon_images.shape

@param('vectorized', (False, True))
def test_interact_with_env_dict_obs(vectorized):
    from dreamer4.dreamer4 import VideoTokenizer, DynamicsWorldModel

    tokenizer = VideoTokenizer(
        512,
        dim_latent=32,
        patch_size=32,
        encoder_depth=2,
        decoder_depth=2,
        time_block_every=2,
        attn_heads=8,
        image_height=256,
        image_width=256,
        attn_kwargs=dict(
            query_heads=16
        )
    )

    dynamics = DynamicsWorldModel(
        512,
        num_agents=1,
        video_tokenizer=tokenizer,
        dim_latent=32,
        dim_proprio=21,
        num_tasks=4,
        num_latent_genes=16,
        num_discrete_actions=4
    )

    from dreamer4.mocks import MockDictEnv

    mock_env = MockDictEnv(
        (256, 256),
        21,
        vectorized = vectorized,
        num_envs = 4 if vectorized else 1,
        terminate_after_step = 3
    )

    experience = dynamics.interact_with_env(
        mock_env,
        max_timesteps = 4,
        env_is_vectorized = vectorized
    )

    assert exists(experience)
    assert experience.proprio.shape[-1] == 21
    assert experience.proprio.shape[1] > 0

@param('prompt_type', ('video', 'image', 'latents'))
@param('with_proprio', (False, True))
@param('with_discrete_actions', (False, True))
@param('with_continuous_actions', (False, True))
@param('with_rewards', (False, True))
def test_prompting_generation(
    prompt_type,
    with_proprio,
    with_discrete_actions,
    with_continuous_actions,
    with_rewards
):
    from einops import rearrange
    from dreamer4.dreamer4 import VideoTokenizer, DynamicsWorldModel

    tokenizer = VideoTokenizer(
        512,
        dim_latent = 32,
        patch_size = 32,
        encoder_depth = 1,
        decoder_depth = 1,
        time_block_every = 1,
        attn_heads = 2,
        image_height = 256,
        image_width = 256,
    )

    dynamics = DynamicsWorldModel(
        512,
        num_agents = 1,
        video_tokenizer = tokenizer,
        dim_latent = 32,
        num_tasks = 1,
        num_discrete_actions = (4, 4) if with_discrete_actions else 0,
        num_continuous_actions = 2 if with_continuous_actions else 0,
        dim_proprio = 21 if with_proprio else None,
        depth = 1,
        time_block_every = 1
    )

    # 1. generate the required prompt components

    prompt_kwargs = dict()

    if prompt_type == 'video':
        prompt_kwargs['prompt'] = torch.randn(2, 3, 1, 256, 256)
    elif prompt_type == 'image':
        prompt_kwargs['prompt'] = torch.randn(2, 3, 256, 256)
    elif prompt_type == 'latents':
        raw_video = torch.randn(2, 3, 1, 256, 256)
        latents = tokenizer.tokenize(raw_video)
        prompt_kwargs['prompt_latents'] = rearrange(latents, 'b t n d -> b t 1 n d')

    if with_proprio:
        prompt_kwargs['prompt_proprio'] = torch.randn(2, 1, 21)

    if with_discrete_actions:
        prompt_kwargs['prompt_discrete_actions'] = torch.randint(0, 4, (2, 1, 2))

    if with_continuous_actions:
        prompt_kwargs['prompt_continuous_actions'] = torch.randn(2, 1, 2)

    if with_rewards:
        prompt_kwargs['prompt_rewards'] = torch.randn(2, 1)

    # 2. execute generation

    generations = dynamics.generate(
        time_steps = 8,
        batch_size = 2,
        image_height = 256,
        image_width = 256,
        return_rewards_per_frame = with_rewards,
        return_agent_actions = (with_discrete_actions or with_continuous_actions),
        return_decoded_video = True,
        **prompt_kwargs
    )

    has_extras = with_rewards or with_proprio or with_discrete_actions or with_continuous_actions

    if has_extras:
        video = generations.video
    else:
        video = generations

    assert video.shape == (2, 3, 8, 256, 256)

    if with_rewards:
        assert generations.rewards.shape == (2, 8)

    if with_proprio:
        assert generations.proprio.shape == (2, 8, 21)

    if with_discrete_actions or with_continuous_actions:
        discrete_actions, continuous_actions = generations.actions

        if with_discrete_actions:
            assert discrete_actions.shape == (2, 8, 2)

        if with_continuous_actions:
            assert continuous_actions.shape == (2, 8, 2)

@param('steps', (1, 2, 4))
def test_rac_like_tokenizer(steps):
    from dreamer4.dreamer4 import VideoTokenizer

    model = VideoTokenizer(
        dim = 32,
        dim_latent = 32,
        patch_size = 4,
        image_height = 32,
        image_width = 32,
        num_latent_tokens = 16,
        encoder_depth = 2,
        decoder_depth = 2,
        time_block_every = 2,
        attn_dim_head = 16,
        attn_heads = 2,
        decoder_flow_steps = steps
    )

    batch = 2
    channels = 3
    time = 2
    height, width = 32, 32

    video = torch.randn(batch, channels, time, height, width)

    loss = model(video)
    assert loss.numel() == 1

    model.eval()
    latents = torch.randn(batch, time, 16, 32)
    with torch.no_grad():
        recon_video = model.decode(latents, height = height, width = width)

    assert recon_video.shape == (batch, channels, time, height, width)

@param('use_time_rnn', (False, True))
@param('use_causal_conv3d', (False, True))
@param('use_shifted_patch_tokenization', (False, True))
def test_e2e_sequential_parallel_cache(use_time_rnn, use_causal_conv3d, use_shifted_patch_tokenization):
    import torch
    from dreamer4.dreamer4 import VideoTokenizer, DynamicsWorldModel

    tokenizer = VideoTokenizer(
        dim = 16,
        dim_latent = 16,
        patch_size = 32,
        image_height = 64,
        image_width = 64,
        num_latent_tokens = 4,
        encoder_depth = 2,
        decoder_depth = 2,
        time_block_every = 2,
        attn_heads = 4,
        attn_dim_head = 16,
        use_causal_conv3d = use_causal_conv3d,
        use_shifted_patch_tokenization = use_shifted_patch_tokenization
    ).eval()

    dynamics = DynamicsWorldModel(
        dim = 32,
        dim_latent = tokenizer.dim_latent,
        num_latent_tokens = tokenizer.num_latent_tokens,
        num_discrete_actions = 2,
        video_tokenizer = tokenizer,
        depth = 1,
        time_block_every = 1,
        policy_head_mlp_depth = 2,
        value_head_mlp_depth = 2,
        attn_heads = 4,
        attn_dim_head = 16,
        use_time_rnn = use_time_rnn
    ).eval()

    video = torch.randn(1, 3, 4, 64, 64)
    discrete_actions = torch.randint(0, 2, (1, 4, 1))

    with torch.no_grad():
        latents_parallel, tokenizer_cache_parallel = tokenizer(
            video,
            return_latents = True,
            return_time_cache = True
        )

        step_sizes = torch.ones((1,))
        signal_levels = torch.full((1, 4), dynamics.max_steps - 1)

        _, (embeds_parallel, _) = dynamics(
            latents = latents_parallel,
            signal_levels = signal_levels,
            step_sizes = step_sizes,
            discrete_actions = discrete_actions,
            return_pred_only = True,
            return_intermediates = True,
            latent_is_noised = True
        )

        policy_embed_parallel = dynamics.policy_head(embeds_parallel.agent)

        tokenizer_cache_sequential = dynamics_cache_sequential = None
        policy_embed_sequential = []

        for frame_idx in range(4):
            latents_sequential, tokenizer_cache_sequential = tokenizer(
                video[:, :, frame_idx],
                return_latents = True,
                time_cache = tokenizer_cache_sequential,
                return_time_cache = True
            )
            seq_action = None if frame_idx == 0 else discrete_actions[:, frame_idx-1:frame_idx]

            _, (intermediates_sequential, dynamics_cache_sequential) = dynamics(
                latents = latents_sequential,
                signal_levels = signal_levels[:, frame_idx:frame_idx+1],
                step_sizes = step_sizes,
                discrete_actions = seq_action,
                time_cache = dynamics_cache_sequential,
                return_pred_only = True,
                return_intermediates = True,
                latent_is_noised = True
            )

            policy_embed_sequential.append(dynamics.policy_head(intermediates_sequential.agent))

        policy_embed_sequential = torch.cat(policy_embed_sequential, dim = 1)

    assert torch.allclose(policy_embed_parallel, policy_embed_sequential, atol = 1e-4)

@param('use_tokenizer', (False, True))
@param('use_aux_encoder', (False, True))
def test_aux_encoder_combinations(use_tokenizer, use_aux_encoder):
    if not (use_tokenizer or use_aux_encoder):
        return

    import torch
    from torch import nn
    from dreamer4.dreamer4 import DynamicsWorldModel, VideoTokenizer
    from dreamer4.mocks import MockEnv

    class MockAuxEncoder(nn.Module):
        def forward(self, x, **kwargs):
            return torch.randn(x.shape[0], x.shape[2], 2, 16, device = x.device)

    both = use_tokenizer and use_aux_encoder
    num_tokens = 4 if both else 2

    tokenizer = VideoTokenizer(
        dim = 16, dim_latent = 16, patch_size = 32, image_height = 64, image_width = 64,
        num_latent_tokens = 2, encoder_depth = 1, decoder_depth = 1,
        time_block_every = 1, attn_heads = 1, attn_dim_head = 8
    ) if use_tokenizer else None

    dynamics = DynamicsWorldModel(
        dim = 16, dim_latent = 16,
        num_latent_tokens = num_tokens, num_spatial_tokens = num_tokens,
        video_tokenizer = tokenizer,
        aux_image_encoder = MockAuxEncoder() if use_aux_encoder else None,
        num_discrete_actions = 2,
        depth = 1, time_block_every = 1, attn_heads = 1, attn_dim_head = 8
    )

    loss = dynamics(video = torch.randn(1, 3, 2, 64, 64))
    assert loss.numel() == 1

    mock_env = MockEnv((64, 64), vectorized = False, num_envs = 1, terminate_after_step = 2)

    experience = dynamics.interact_with_env(mock_env, max_timesteps = 2, env_is_vectorized = False)
    assert experience.latents.shape[-2] == num_tokens

@param('latent_consistency_loss_weight', (0., 1.))
def test_latent_consistency_loss(latent_consistency_loss_weight):
    import torch
    from dreamer4.dreamer4 import VideoTokenizer

    model = VideoTokenizer(
        dim = 16,
        dim_latent = 16,
        patch_size = 8,
        image_height = 64,
        image_width = 64,
        num_latent_tokens = 4,
        encoder_depth = 1,
        decoder_depth = 1,
        time_block_every = 1,
        attn_heads = 1,
        attn_dim_head = 16,
        latent_consistency_loss_weight = latent_consistency_loss_weight
    )

    video = torch.randn(2, 3, 2, 64, 64)
    loss, (losses, recon_video) = model(video, return_intermediates=True)

    assert loss.numel() == 1

    if latent_consistency_loss_weight > 0.:
        assert losses.latent_consistency.item() > 0.
    else:
        assert losses.latent_consistency.item() == 0.

def test_moss_sequential_caching():
    from dreamer4.dreamer4 import VideoTokenizer

    tokenizer = VideoTokenizer(
        dim = 128,
        dim_latent = 32,
        patch_size = 4,
        num_latent_tokens = 32,
        channels = 3,
        image_height = 16,
        image_width = 16,
        encoder_depth = 4,
        decoder_depth = 2,
        encoder_moss_layers = (2,),
        decoder_moss_layers = (1,),
        moss_kwargs = dict(causal = True),
        lpips_loss_weight = 0.,
        use_causal_conv3d = False,
        use_shifted_patch_tokenization = False
    )

    tokenizer.eval()

    video = torch.randn(1, 3, 5, 16, 16)

    with torch.no_grad():

        # parallel encode

        parallel_latents = tokenizer(video, return_latents = True)

        # sequential encode with caching

        time_cache = None
        seq_latents = []

        for t in range(5):
            frame = video[:, :, t:t+1]
            frame_latents, time_cache = tokenizer(frame, return_latents = True, return_time_cache = True, time_cache = time_cache)
            seq_latents.append(frame_latents)

        seq_latents = torch.cat(seq_latents, dim = 1)

        assert torch.allclose(parallel_latents, seq_latents, atol = 1e-4)

        # test decoder with moss

        loss = tokenizer(video)
        assert loss.numel() == 1

@param('slot_attention_initted_latents', (False, True))
@param('decoder_slot_attention_initted_spatial_tokens', (False, True))
def test_tokenizer_slot_attention(
    slot_attention_initted_latents,
    decoder_slot_attention_initted_spatial_tokens
):
    from dreamer4.dreamer4 import VideoTokenizer

    tokenizer = VideoTokenizer(
        16,
        encoder_depth = 1,
        decoder_depth = 1,
        time_block_every = 1,
        dim_latent = 16,
        patch_size = 16,
        attn_dim_head = 8,
        num_latent_tokens = 4,
        slot_attention_initted_latents = slot_attention_initted_latents,
        decoder_slot_attention_initted_spatial_tokens = decoder_slot_attention_initted_spatial_tokens
    )

    video = torch.randn(2, 3, 4, 32, 32)
    loss = tokenizer(video)
    assert loss.numel() == 1

    latents = tokenizer(video, return_latents = True)
    assert latents.shape[-1] == 16

    recon = tokenizer.decode(latents, 32, 32)
    assert recon.shape == video.shape
import pytest

def test_tokenizer_with_h_net():
    from dreamer4.dreamer4 import VideoTokenizer
    import torch

    tokenizer = VideoTokenizer(
        dim = 128,
        dim_latent = 32,
        patch_size = 4,
        num_latent_tokens = 32,
        channels = 3,
        image_height = 32,
        image_width = 32,
        encoder_depth = 2,
        decoder_depth = 2,
        time_block_every = 2,
        attn_dim_head = 32,
        attn_heads = 4,
        h_net_layer = 1,
        h_net_kwargs = dict(depth = 2, heads = 4, dim_head = 32)
    )

    video = torch.randn(2, 3, 4, 32, 32)
    loss, (losses, recon) = tokenizer(video, return_intermediates=True)

    assert recon.shape == video.shape
    assert isinstance(losses.h_net, torch.Tensor)
    assert losses.h_net.item() > 0.

def test_dynamics_apply_fire():
    from dreamer4.dreamer4 import DynamicsWorldModel
    import torch

    model = DynamicsWorldModel(
        dim = 32,
        dim_latent = 16,
        num_latent_tokens = 16,
        depth = 2,
        attn_heads = 2,
        num_continuous_actions = 4,
        num_discrete_actions = 0,
        multi_token_pred_len = 1,
        use_loss_normalization = False
    )

    model.apply_fire_(num_iters = 2)

def test_axial_space_time_transformer_with_h_net():
    from dreamer4.dreamer4 import AxialSpaceTimeTransformer
    import torch

    transformer = AxialSpaceTimeTransformer(
        dim = 128,
        depth = 4,
        attn_heads = 4,
        attn_dim_head = 32,
        time_block_every = 2,
        space_height = 8,
        space_width = 8,
        h_net_layer = 1,
        h_net_kwargs = dict(depth = 2, heads = 4, dim_head = 32)
    )

    tokens = torch.randn(2, 4, 8 * 8, 128) # (b, t, s, d)
    out, intermediates = transformer(tokens, return_intermediates = True)

    assert out.shape == tokens.shape
    assert isinstance(intermediates.h_net_loss, torch.Tensor)
    assert intermediates.h_net_loss.item() > 0.

def test_dynamics_model_with_h_net_caching():
    from dreamer4.dreamer4 import DynamicsWorldModel
    import torch

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = DynamicsWorldModel(
        dim=32,
        dim_latent=16,
        num_latent_tokens=16,
        depth=2,
        time_block_every=1,  # use 1 to test full temporal attention
        spatial_pre_encoder_depth=2,
        action_pre_encoder_depth=2,
        value_head_mlp_depth=1,
        policy_head_mlp_depth=1,
        attn_heads=2,
        num_continuous_actions=4,
        num_discrete_actions=0,
        multi_token_pred_len=1,
        use_loss_normalization=False,
        transformer_kwargs=dict(
            h_net_layer=1,
            h_net_kwargs=dict(depth=1, heads=2, dim_head=16)
        )
    ).to(device)

    model.eval()

    seq_len = 4
    batch_size = 2

    actions_seq = torch.randn(batch_size, seq_len, 4, device='cpu')
    latents = torch.randn(batch_size, seq_len, 16, 16, device='cpu')
    signal_levels = torch.randint(0, 10, (batch_size, seq_len), device='cpu')
    step_sizes_log2 = torch.zeros((batch_size,), device='cpu', dtype=torch.long)

    with torch.no_grad():
        parallel_pred, (embeds, _) = model(
            latents=latents,
            continuous_actions=actions_seq,
            signal_levels=signal_levels,
            step_sizes_log2=step_sizes_log2,
            latent_is_noised=True,
            return_pred_only=True,
            return_intermediates=True
        )

        seq_embeds_list = []
        seq_flow_list = []
        time_cache = None

        for t in range(seq_len):
            latents_t = latents[:, t:t+1]
            signal_levels_t = signal_levels[:, t:t+1]

            if t == 0:
                actions_t = torch.zeros_like(actions_seq[:, 0:1])
            else:
                actions_t = actions_seq[:, t-1:t]

            pred_t, (embeds_t, intermediates) = model(
                latents=latents_t,
                continuous_actions=actions_t,
                signal_levels=signal_levels_t,
                step_sizes_log2=step_sizes_log2,
                latent_is_noised=True,
                time_cache=time_cache,
                return_pred_only=True,
                return_intermediates=True
            )
            time_cache = intermediates
            seq_embeds_list.append(embeds_t.agent)
            seq_flow_list.append(pred_t.flow)

        seq_agent_tokens = torch.cat(seq_embeds_list, dim=1)
        seq_flow = torch.cat(seq_flow_list, dim=1)

    assert torch.allclose(embeds.agent, seq_agent_tokens, atol=1e-5), "Agent tokens diverge"
    assert torch.allclose(parallel_pred.flow, seq_flow, atol=1e-5), "Flow output diverges"

@pytest.mark.parametrize('mot_temporal', [True, False])
def test_tokenizer_mot_temporal(mot_temporal):
    from dreamer4.dreamer4 import VideoTokenizer
    import torch

    tokenizer = VideoTokenizer(
        dim = 16,
        dim_latent = 8,
        patch_size = 2,
        num_latent_tokens = 4,
        channels = 3,
        image_height = 8,
        image_width = 8,
        encoder_depth = 2,
        decoder_depth = 2,
        time_block_every = 2,
        attn_dim_head = 16,
        attn_heads = 2,
        mot_temporal = mot_temporal
    )

    tokenizer.eval()

    batch_size = 2
    seq_len = 3

    video = torch.randn(batch_size, 3, seq_len, 8, 8)

    with torch.no_grad():
        latents_parallel, _ = tokenizer(
            video,
            return_latents=True,
            return_time_cache=True
        )

        seq_latents_list = []
        time_cache = None

        for t in range(seq_len):
            video_t = video[:, :, t:t+1]
            latents_t, time_cache = tokenizer(
                video_t,
                return_latents=True,
                time_cache=time_cache,
                return_time_cache=True
            )
            seq_latents_list.append(latents_t)

        latents_seq = torch.cat(seq_latents_list, dim=1)

    assert torch.allclose(latents_parallel, latents_seq, atol = 1e-5), "Tokenizer latents diverge"

@pytest.mark.parametrize('mot_temporal', [True, False])
def test_dynamics_mot_temporal(mot_temporal):
    from dreamer4.dreamer4 import DynamicsWorldModel
    import torch
    import torch.nn.functional as F

    model = DynamicsWorldModel(
        dim = 16,
        dim_latent = 4,
        num_latent_tokens = 4,
        num_spatial_tokens = 4,
        num_agents = 1,
        num_discrete_actions = 2,
        depth = 2,
        mot_temporal = mot_temporal
    )

    model.eval()

    batch_size = 2
    seq_len = 3

    latents = torch.randn(batch_size, seq_len, 4, 4)
    actions = torch.randint(0, 2, (batch_size, seq_len, 1))
    signal_levels = torch.randint(0, 10, (batch_size, seq_len))
    step_sizes_log2 = torch.zeros((batch_size,), dtype=torch.long)

    with torch.no_grad():
        pred_parallel, _ = model(
            latents = latents,
            discrete_actions = actions,
            signal_levels = signal_levels,
            step_sizes_log2 = step_sizes_log2,
            latent_is_noised = True,
            return_pred_only = True,
            return_intermediates = True
        )

        seq_flow_list = []
        time_cache = None

        padded_actions = F.pad(actions[:, :-1], (0, 0, 1, 0), value = 0)

        for t in range(seq_len):
            latents_t = latents[:, t:t+1]
            signal_levels_t = signal_levels[:, t:t+1]
            actions_t = padded_actions[:, t:t+1]

            pred_t, (_, intermediates) = model(
                latents = latents_t,
                discrete_actions = actions_t,
                signal_levels = signal_levels_t,
                step_sizes_log2 = step_sizes_log2,
                latent_is_noised = True,
                time_cache = time_cache,
                return_pred_only = True,
                return_intermediates = True
            )
            time_cache = intermediates
            seq_flow_list.append(pred_t.flow)

        seq_flow = torch.cat(seq_flow_list, dim=1)

    assert torch.allclose(pred_parallel.flow, seq_flow, atol = 1e-5), "Dynamics flow output diverges"

def test_latent_init_patch_size():
    from dreamer4.dreamer4 import VideoTokenizer

    tokenizer = VideoTokenizer(
        dim = 16,
        encoder_depth = 1,
        decoder_depth = 1,
        time_block_every = 1,
        dim_latent = 16,
        patch_size = 8,
        latent_init_patch_size = 4,
        attn_dim_head = 8,
        num_latent_tokens = 4,
        image_height = 32,
        image_width = 32,
        slot_attention_initted_latents = True
    )

    video = torch.randn(2, 3, 2, 32, 32)
    latents = tokenizer(video, return_latents=True)
    assert latents.shape[-1] == 16
    assert latents.shape[-2] == 4

    loss = tokenizer(video)
    assert loss.numel() == 1

    # Also test same patch size
    tokenizer_same = VideoTokenizer(
        dim = 16,
        encoder_depth = 1,
        decoder_depth = 1,
        time_block_every = 1,
        dim_latent = 16,
        patch_size = 8,
        latent_init_patch_size = 8,
        attn_dim_head = 8,
        num_latent_tokens = 4,
        image_height = 32,
        image_width = 32,
        slot_attention_initted_latents = True
    )

    latents_same = tokenizer_same(video, return_latents=True)
    assert latents_same.shape[-1] == 16
    assert latents_same.shape[-2] == 4

def test_aug_conditioning():
    from dreamer4.dreamer4 import VideoTokenizer
    tokenizer = VideoTokenizer(
        dim = 128,
        dim_latent = 16,
        patch_size = 8,
        encoder_depth = 2,
        decoder_depth = 2,
        attn_dim_head = 8,
        num_latent_tokens = 4,
        image_height = 32,
        image_width = 32,
        has_aug_conditioning = True
    )

    video = torch.randn(2, 3, 5, 32, 32)
    aug_id = torch.randint(0, 3, (2,))

    latents = tokenizer(video, aug_id = aug_id, return_latents = True)
    assert latents.shape[-1] == 16
    assert latents.shape[-2] == 4

    loss = tokenizer(video, aug_id = aug_id)
    assert loss.numel() == 1
    assert loss >= 0.

@param('shift_action_tokens', (False, True))
def test_dynamics_aug_conditioning(shift_action_tokens):
    from dreamer4.dreamer4 import VideoTokenizer, DynamicsWorldModel

    tokenizer = VideoTokenizer(
        dim = 16,
        dim_latent = 16,
        patch_size = 8,
        encoder_depth = 1,
        decoder_depth = 1,
        attn_dim_head = 8,
        num_latent_tokens = 4,
        image_height = 32,
        image_width = 32,
        has_aug_conditioning = True
    )

    dynamics = DynamicsWorldModel(
        dim = 16,
        video_tokenizer = tokenizer,
        dim_latent = 16,
        max_steps = 64,
        num_latent_tokens = 4,
        depth = 1,
        num_discrete_actions = 4,
        attn_dim_head = 8,
        has_aug_conditioning = True
    )

    video = torch.randn(2, 3, 5, 32, 32)
    discrete_actions = torch.randint(0, 4, (2, 4, 1))
    aug_id = torch.randint(0, 3, (2,))
    lens = torch.full((2,), 4, dtype = torch.long)

    loss, *_ = dynamics(video = video, discrete_actions = discrete_actions, aug_id = aug_id, lens = lens, shift_action_tokens = shift_action_tokens, return_all_losses = True)

    assert loss.numel() == 1
    assert loss >= 0.

    loss_int, *_ = dynamics(video = video, discrete_actions = discrete_actions, aug_id = 1, lens = lens, shift_action_tokens = shift_action_tokens, return_all_losses = True)
    assert loss_int.numel() == 1

@param('loss_type, detach_target, sigreg_num_subspaces, predict_residual', [
    ('smooth_l1', False, 4, True),
    ('cosine', True, None, False)
])
def test_latent_ar_loss(loss_type, detach_target, sigreg_num_subspaces, predict_residual):
    from dreamer4.dreamer4 import LatentAutoregressiveLoss
    import torch

    latent_ar_loss = LatentAutoregressiveLoss(
        dim = 512,
        loss_type = loss_type,
        detach_target = detach_target,
        sigreg_num_subspaces = sigreg_num_subspaces,
        predict_residual = predict_residual
    )

    loss, sigreg, pred = latent_ar_loss(torch.randn(2, 4, 512))
    assert loss.ndim == 0

    loss, pred = latent_ar_loss(torch.randn(2, 4, 512), return_unreduced_loss = True)
    assert loss.shape == (2, 3, 512)

@param('decoder_flow_steps, separate_flow_decoder, override_grad_frac', [
    (1, False, None),
    (4, False, None),
    (4, True, None),
    (4, True, lambda t: (t < 0.5).float())
])
def test_separate_flow_decoder(
    decoder_flow_steps,
    separate_flow_decoder,
    override_grad_frac
):
    from dreamer4.dreamer4 import VideoTokenizer
    import torch

    tokenizer = VideoTokenizer(
        dim = 256,
        dim_latent = 16,
        patch_size = 4,
        image_height = 32,
        image_width = 32,
        num_latent_tokens = 4,
        encoder_depth = 1,
        decoder_depth = 1,
        decoder_flow_steps = decoder_flow_steps,
        separate_flow_decoder = separate_flow_decoder,
        flow_decoder_train_prob = 0.5,
        latent_receive_grad_frac = override_grad_frac
    )
    video = torch.randn(1, 3, 2, 32, 32)

    # test parameter separation
    if separate_flow_decoder:
        decoder_params = list(tokenizer.decoder.parameters())
        flow_decoder_params = list(tokenizer.flow_decoder.parameters())

        assert len(decoder_params) == len(flow_decoder_params)
        for p1, p2 in zip(decoder_params, flow_decoder_params):
            assert p1 is not p2, 'parameters must not be shared between base decoder and flow decoder'

    # test forward
    loss = tokenizer(video)
    assert loss.numel() == 1
    loss.backward()

    # test inference
    latents = tokenizer(video, return_latents = True)
    decoded_video = tokenizer.decode(latents, height=32, width=32)
    assert decoded_video.shape == video.shape

@param('space_attention_use_pope', (False, True))
def test_space_pope(space_attention_use_pope):
    from dreamer4.dreamer4 import VideoTokenizer, special_token_mask, block_mask_special_tokens_right
    import torch

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    try:
        from torch.nn.attention.flex_attention import create_block_mask
        has_flex = True
    except ImportError:
        has_flex = False

    tokenizer = VideoTokenizer(
        dim = 16,
        dim_latent = 16,
        patch_size = 4,
        num_latent_tokens = 4,
        channels = 3,
        image_height = 16,
        image_width = 16,
        encoder_depth = 1,
        decoder_depth = 1,
        time_block_every = 1,
        attn_dim_head = 16,
        attn_heads = 2,
        lpips_loss_weight = 0.,
        space_attention_use_pope = space_attention_use_pope
    ).to(device)

    # test forward
    video = torch.randn(1, 3, 2, 16, 16, device = device)
    loss = tokenizer(video)
    assert loss.numel() == 1

    # if checking pope mask
    if not space_attention_use_pope or not has_flex:
        return

    space_seq_len = (16 // 4) ** 2 + 4
    num_latents = 4

    q_seq = torch.arange(space_seq_len, device = device)
    k_seq = torch.arange(space_seq_len, device = device)
    dense_mask = special_token_mask(q_seq, k_seq, space_seq_len, num_latents, False)

    block_mask_fn = block_mask_special_tokens_right(space_seq_len, num_latents, False)
    flex_block_mask = create_block_mask(block_mask_fn, 1, 1, space_seq_len, space_seq_len, device = device)

    from einops import rearrange
    flex_dense = flex_block_mask.to_dense()
    assert torch.all(dense_mask == rearrange(flex_dense, '1 1 q k -> q k'))

def test_actor_spr_wrapper():
    from dreamer4.dreamer4 import ActionEmbedder, ActorSPRWrapper

    # parameters
    batch_size = 2
    seq_len = 10
    dim = 64
    num_discrete_actions = 4
    num_continuous_actions = 2

    action_embedder = ActionEmbedder(
        dim = dim,
        num_discrete_actions = num_discrete_actions,
        num_continuous_actions = num_continuous_actions,
        can_unembed = True,
        unembed_dim = dim * 4,
        num_unembed_preds = 1
    )

    wrapper = ActorSPRWrapper(
        action_embedder = action_embedder,
        dim = dim * 4,
        num_rollouts = 3,
        spr_loss_weight = 1.0,
        kl_loss_weight = 1.0,
        sigreg_loss_weight = 0.05
    )

    policy_embed = torch.randn(batch_size, seq_len, dim * 4)
    discrete_actions = torch.randint(0, num_discrete_actions, (batch_size, seq_len, 1))
    continuous_actions = torch.randn(batch_size, seq_len, num_continuous_actions)
    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)

    total_loss, losses = wrapper(
        policy_embed=policy_embed,
        discrete_actions=discrete_actions,
        continuous_actions=continuous_actions,
        mask=mask
    )

    assert total_loss.ndim == 0
    assert total_loss.item() >= 0

    spr_loss, kl_loss, sigreg_loss = losses
    assert spr_loss.item() >= 0
    assert kl_loss.item() >= 0
    assert sigreg_loss.item() >= 0

def test_dynamic_rollout_loss_weights():
    from dreamer4.dreamer4 import dynamic_rollout_loss_weights

    # step losses of shape (r, b, n)
    # 3 rollout steps, batch 2, seq 4
    r, b, n = 3, 2, 4
    step_losses = torch.tensor([
        [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
        [[0.2, 0.3, 0.4, 0.5], [0.6, 0.7, 0.8, 0.9]],
        [[0.3, 0.4, 0.5, 0.6], [0.7, 0.8, 0.9, 1.0]],
    ])

    decay = 1.5
    weights = dynamic_rollout_loss_weights(step_losses, decay = decay)

    assert weights.shape == (r, b, n)
    # first rollout step (step 0) must have weight 1.0 because cumulative loss of preceding steps is 0
    assert torch.allclose(weights[0], torch.ones(b, n))
    # second rollout step (step 1) has weight exp(-decay * step_losses[0])
    assert torch.allclose(weights[1], (-decay * step_losses[0]).exp())
    # third rollout step (step 2) has weight exp(-decay * (step_losses[0] + step_losses[1]))
    assert torch.allclose(weights[2], (-decay * (step_losses[0] + step_losses[1])).exp())

def test_actor_spr_wrapper_dynamic_rollout():
    from dreamer4.dreamer4 import ActionEmbedder, ActorSPRWrapper, ActorNextLatentWrapper

    assert ActorNextLatentWrapper is ActorSPRWrapper

    batch_size = 2
    seq_len = 8
    dim = 32
    num_discrete_actions = 3
    num_continuous_actions = 1

    action_embedder = ActionEmbedder(
        dim = dim,
        num_discrete_actions = num_discrete_actions,
        num_continuous_actions = num_continuous_actions,
        can_unembed = True,
        unembed_dim = dim * 4,
        num_unembed_preds = 1
    )

    # test with dynamic_rollout_loss_weight = True (default) and num_rollouts = 3
    wrapper = ActorSPRWrapper(
        action_embedder = action_embedder,
        dim = dim * 4,
        num_rollouts = 3,
        spr_loss_weight = 1.0,
        kl_loss_weight = 1.0,
        sigreg_loss_weight = 0.05,
        dynamic_rollout_loss_weight = True,
        dynamic_loss_decay = 2.0
    )

    policy_embed = torch.randn(batch_size, seq_len, dim * 4, requires_grad = True)
    discrete_actions = torch.randint(0, num_discrete_actions, (batch_size, seq_len, 1))
    continuous_actions = torch.randn(batch_size, seq_len, num_continuous_actions)
    mask = torch.ones(batch_size, seq_len, dtype = torch.bool)

    total_loss, (spr_loss, kl_loss, sigreg_loss) = wrapper(
        policy_embed = policy_embed,
        discrete_actions = discrete_actions,
        continuous_actions = continuous_actions,
        mask = mask
    )

    assert total_loss.ndim == 0
    assert total_loss.item() > 0
    assert spr_loss.item() > 0

    total_loss.backward()
    assert policy_embed.grad is not None

    # test with num_rollouts = 1 (no rollout, dynamic weight not applied)
    wrapper_1_step = ActorSPRWrapper(
        action_embedder = action_embedder,
        dim = dim * 4,
        num_rollouts = 1,
        spr_loss_weight = 1.0,
        kl_loss_weight = 1.0,
        sigreg_loss_weight = 0.05,
        dynamic_rollout_loss_weight = True
    )

    policy_embed_1 = torch.randn(batch_size, seq_len, dim * 4)
    total_loss_1, _ = wrapper_1_step(
        policy_embed = policy_embed_1,
        discrete_actions = discrete_actions,
        continuous_actions = continuous_actions,
        mask = mask
    )
    assert total_loss_1.ndim == 0
    assert total_loss_1.item() > 0

@param('encode_temporal_diff', (False, True))
def test_temporal_diff(encode_temporal_diff):
    from dreamer4.dreamer4 import VideoTokenizer

    tokenizer = VideoTokenizer(
        16,
        encoder_depth = 1,
        decoder_depth = 1,
        time_block_every = 1,
        dim_latent = 16,
        patch_size = 16,
        attn_dim_head = 8,
        num_latent_tokens = 4,
        lpips_loss_weight = 0.,
        encode_temporal_diff = encode_temporal_diff
    )

    video = torch.randn(2, 3, 4, 32, 32)

    loss, (losses, recon_video, *rest) = tokenizer(video, return_intermediates = True)
    loss.backward()

    latents = tokenizer.tokenize(video)
    out = tokenizer.decode(latents, height = 32, width = 32)

    assert out.shape == video.shape

@param('custom_activation', (False, True))
def test_custom_activations(custom_activation):
    from dreamer4.dreamer4 import VideoTokenizer, DynamicsWorldModel

    act = 'relu_squared' if custom_activation else 'silu'
    ff_kwargs = dict(activation=act)

    tokenizer = VideoTokenizer(
        dim=16,
        encoder_depth=1,
        decoder_depth=1,
        time_block_every=1,
        dim_latent=16,
        patch_size=16,
        num_latent_tokens=4,
        decoder_pos_emb_mlp_activation=act,
        ff_kwargs=ff_kwargs
    )

    world_model = DynamicsWorldModel(
        dim=16,
        video_tokenizer=tokenizer,
        dim_latent=16,
        max_steps=16,
        num_tasks=2,
        num_latent_tokens=4,
        depth=1,
        num_spatial_tokens=2,
        num_discrete_actions=4,
        spatial_pre_encoder_depth=1,
        action_pre_encoder_depth=1,
        ssl_lapo=True,
        ssl_tem=True,
        lapo_kwargs=dict(
            latent_action_embed_mlp_activation=act,
            pred_next_state_embed_mlp_activation=act,
            pred_raw_latent_mlp_activation=act
        ),
        tem_kwargs=dict(
            learned_relative_encode_mlp_activation=act,
            init_hiddens_mlp_activation=act,
            sensory_encoder_mlp_activation=act,
            sensory_decoder_mlp_activation=act
        ),
        actor_spr=True,
        actor_nlp_kwargs=dict(
            dynamics_mlp_activation=act
        ),
        latent_ar=True,
        latent_ar_layer=0,
        latent_ar_kwargs=dict(
            mlp_activation=act
        ),
        policy_head_mlp_activation=act,
        value_head_mlp_activation=act,
        agent_state_pred_mlp_activation=act,
        state_terminal_pred_mlp_activation=act,
        pred_rewards_mlp_activation=act,
        pred_terminals_mlp_activation=act,
        pred_is_truncated_mlp_activation=act,
        ff_kwargs=ff_kwargs
    )

    assert exists(tokenizer)
    assert exists(world_model)

    video = torch.randn(1, 3, 2, 32, 32)
    actions = torch.randint(0, 4, (1, 2, 1))

    latents = tokenizer(video, return_latents=True)
    assert exists(latents)

    loss = world_model(
        video=video,
        discrete_actions=actions
    )
    assert exists(loss)

    loss.backward()

def test_memmap_replay(tmp_path):
    from torch.utils._pytree import tree_flatten
    from dreamer4.dreamer4 import Actions, Experience, is_tensor, DynamicsWorldModel, combine_experiences

    time = 10

    def make_exp(batch):
        return Experience(
            latents = torch.randn(batch, time, 32),
            actions = Actions(discrete = torch.randint(0, 2, (batch, time, 1)), continuous = None),
            rewards = torch.randn(batch, time),
            terminals = torch.randint(0, 2, (batch,), dtype = torch.bool),
            lens = torch.full((batch,), time),
            is_truncated = torch.zeros((batch,), dtype = torch.bool),
            episode_return = torch.randn(batch)
        )

    # combine multiple experiences and write to buffer

    exp = combine_experiences([make_exp(2), make_exp(3)])
    batch = 5

    buffer = Experience.create_memmap_replay_buffer(
        exp,
        str(tmp_path / 'buffer'),
        max_episodes = 10,
        max_timesteps = time,
        overwrite = True,
        circular = True
    )

    exp.add_to_memmap_buffer(buffer)
    assert len(buffer) == batch

    # rehydrate from buffer and verify round-trip

    rehydrated = Experience.from_buffer_dict(next(iter(buffer.dataloader(batch_size = batch))))

    exp_flat, _ = tree_flatten(vars(exp))
    re_flat, _ = tree_flatten(vars(rehydrated))

    for orig, recon in zip(exp_flat, re_flat):
        if is_tensor(recon):
            orig_t = orig if is_tensor(orig) else torch.tensor([orig] * batch)
            assert torch.allclose(orig_t.float(), recon.float())
        else:
            assert orig == recon

    # verify rehydrated experience can be fed through world model

    world_model = DynamicsWorldModel(
        dim = 64,
        dim_latent = 32,
        num_discrete_actions = 2,
        num_spatial_tokens = 4,
        num_latent_tokens = 1
    )

    loss = world_model(
        latents = rehydrated.latents,
        discrete_actions = rehydrated.actions.discrete,
        rewards = rehydrated.rewards,
        terminals = rehydrated.terminals
    )

    assert loss.ndim == 0
    loss.backward()

    # clear and verify empty

    buffer.clear()
    assert len(buffer) == 0

def test_video_tokenizer_trainer():
    from dreamer4.dreamer4 import VideoTokenizer
    from dreamer4.trainers import VideoDataset, VideoTokenizerTrainer, video_tensor_collate_fn

    tokenizer = VideoTokenizer(
        dim = 16,
        patch_size = 8,
        dim_latent = 32,
        num_latent_tokens = 1,
        image_height = 64,
        image_width = 64,
        lpips_loss_weight = 0.
    )

    dataset = VideoDataset(
        folder = 'tests/mock_videos',
        image_size = 64,
        exts = ['mp4']
    )

    trainer = VideoTokenizerTrainer(
        model = tokenizer,
        dataset = dataset,
        batch_size = 2,
        num_train_steps = 1,
        collate_fn = video_tensor_collate_fn
    )

    trainer()

def test_dynamics_save_load(tmp_path):
    import os
    import torch
    from pathlib import Path
    from torch_einops_utils.nn import count_parameters
    from dreamer4.dreamer4 import VideoTokenizer, DynamicsWorldModel

    tokenizer = VideoTokenizer(
        dim = 128,
        dim_latent = 16,
        patch_size = 8,
        image_height = 64,
        image_width = 64,
        encoder_depth = 2,
        decoder_depth = 2,
    )

    model = DynamicsWorldModel(
        video_tokenizer = tokenizer,
        dim_latent = tokenizer.dim_latent,
        dim = 256,
        depth = 2,
        attn_dim_head = 32,
        attn_heads = 4,
        num_continuous_actions = 0,
        num_discrete_actions = 0,
    )

    assert model.video_tokenizer is not tokenizer, "Tokenizer was not deepcopied!"
    for param in model.video_tokenizer.parameters():
        assert not param.requires_grad, "Tokenizer parameters should not require gradients"
    assert not model.video_tokenizer.training, "Tokenizer should be in eval mode"

    save_path = tmp_path / 'test_dyn.pt'
    model.save(save_path)

    # Using init_and_load provided by @save_load from torch_einops_utils

    reconstituted_model = DynamicsWorldModel.init_and_load(save_path, strict=True)

    assert exists(reconstituted_model.video_tokenizer), "Tokenizer was not reconstituted!"
    assert reconstituted_model.video_tokenizer.dim_latent == tokenizer.dim_latent, "Tokenizer config mismatch!"

    # Assert parameters match
    model_params = count_parameters(model)
    recon_params = count_parameters(reconstituted_model)
    assert model_params == recon_params, f"Weights mismatch: {model_params} != {recon_params}"

@pytest.mark.parametrize('action_type', ['discrete', 'continuous', 'multi_discrete'])
def test_actions_e2e(tmp_path, action_type):
    import torch
    import gymnasium as gym
    import numpy as np
    from dreamer4.dreamer4 import VideoTokenizer, DynamicsWorldModel
    from dreamer4.trainers import VideoTrajectoryDataset, BehaviorCloneTrainer
    from dreamer4.env import RecordToFolderEnvWrapper

    data_folder = tmp_path / 'mock_videos'
    data_folder.mkdir(exist_ok=True, parents=True)

    class RenderObsWrapper(gym.ObservationWrapper):
        def observation(self, obs):
            img = self.env.render()
            import cv2
            return cv2.resize(img, (64, 64))

    if action_type == 'discrete':
        raw_env = RenderObsWrapper(gym.make('CartPole-v1', render_mode = 'rgb_array'))
    elif action_type == 'continuous':
        raw_env = RenderObsWrapper(gym.make('LunarLanderContinuous-v3', render_mode = 'rgb_array'))
    elif action_type == 'multi_discrete':
        class MockMultiDiscreteEnv(gym.Env):
            def __init__(self):
                self.action_space = gym.spaces.MultiDiscrete([3, 4])
                self.observation_space = gym.spaces.Box(low=0, high=255, shape=(64, 64, 3), dtype=np.uint8)
            def reset(self, **kwargs):
                return self.observation_space.sample(), {}
            def step(self, action):
                return self.observation_space.sample(), 1.0, False, False, {}
            def render(self):
                return self.observation_space.sample()
        raw_env = MockMultiDiscreteEnv()

    env = RecordToFolderEnvWrapper(raw_env, folder = str(data_folder))
    env.reset()
    for _ in range(8):
        if action_type == 'continuous':
            action = np.random.uniform(0.0, 1.0, size=env.action_space.shape).astype(np.float32)
            env.step(action)
        else:
            env.step(env.action_space.sample())
    env.close()

    tokenizer = VideoTokenizer(
        dim = 16,
        patch_size = 8,
        dim_latent = 32,
        num_latent_tokens = 1,
        image_height = 64,
        image_width = 64
    )
    tokenizer.eval().requires_grad_(False)

    dataset = VideoTrajectoryDataset(
        folder = str(data_folder),
        image_size = 64,
        channels = 3,
        max_num_frames = 8,
        exts = ['mp4']
    )

    assert len(dataset) > 0, "No datasets found!"
    sample = dataset[0]

    num_discrete_actions = 0
    num_continuous_actions = 0

    if action_type == 'discrete':
        num_discrete_actions = int(raw_env.action_space.n)
    elif action_type == 'continuous':
        num_continuous_actions = int(raw_env.action_space.shape[0])
    elif action_type == 'multi_discrete':
        num_discrete_actions = tuple(raw_env.action_space.nvec)

    model = DynamicsWorldModel(
        video_tokenizer = tokenizer,
        dim_latent = tokenizer.dim_latent,
        dim = 16,
        depth = 1,
        attn_dim_head = 8,
        attn_heads = 2,
        num_continuous_actions = num_continuous_actions,
        num_discrete_actions = num_discrete_actions
    )

    trainer = BehaviorCloneTrainer(
        model = model,
        dataset = dataset,
        batch_size = 2,
        learning_rate = 3e-4,
        num_train_steps = 2,
        checkpoint_every = 0,
        log_video = False,
        log_video_every = 0,
        use_tensorboard = False,
        use_wandb = False,
        log_dir = str(tmp_path / 'logs_test')
    )

    trainer()

@pytest.mark.parametrize('byol_use_sem', (False, True))
def test_video_byol(byol_use_sem):
    from dreamer4.trainers import VideoTokenizerTrainer
    from dreamer4.dreamer4 import VideoTokenizer
    from torch.utils.data import Dataset

    class MockDataset(Dataset):
        def __len__(self):
            return 2

        def __getitem__(self, idx):
            return dict(
                video = torch.randn(3, 2, 64, 64),
                time_lens = 2
            )

    dataset = MockDataset()

    tokenizer = VideoTokenizer(
        16,
        encoder_depth = 1,
        decoder_depth = 1,
        time_block_every = 1,
        dim_latent = 16,
        patch_size = 32,
        attn_dim_head = 16,
        num_latent_tokens = 4,
        has_byol = True,
        byol_use_sem = byol_use_sem
    )

    trainer = VideoTokenizerTrainer(
        tokenizer,
        dataset = dataset,
        num_train_steps = 1,
        batch_size = 1,
        cpu = True,
        max_grad_norm = 0.5,
        use_ema = True
    )

    trainer()

def test_state_entropy_bonus_e2e():
    import torch
    from dreamer4.dreamer4 import DynamicsWorldModel, VideoTokenizer
    from dreamer4.mocks import MockEnv

    tokenizer = VideoTokenizer(
        dim = 16, dim_latent = 16, patch_size = 32, image_height = 64, image_width = 64,
        num_latent_tokens = 2, encoder_depth = 1, decoder_depth = 1,
        time_block_every = 1, attn_heads = 1, attn_dim_head = 8
    )

    world_model = DynamicsWorldModel(
        dim = 16, dim_latent = 16,
        num_latent_tokens = 2, num_spatial_tokens = 2,
        video_tokenizer = tokenizer,
        num_discrete_actions = 2,
        depth = 1, time_block_every = 1, attn_heads = 1, attn_dim_head = 8,
        add_state_pred_head = True,
        state_entropy_bonus_weight = 0.05
    )

    mock_env = MockEnv((64, 64), vectorized = False, num_envs = 1, terminate_after_step = 2)

    experience = world_model.interact_with_env(mock_env, max_timesteps = 2, env_is_vectorized = False)
    assert exists(experience)

@param('clip_decoded', (True, False))
def test_hallucination_metric(clip_decoded):
    import torch
    from dreamer4.dreamer4 import DynamicsWorldModel, VideoTokenizer

    tokenizer = VideoTokenizer(
        dim = 16,
        dim_latent = 16,
        patch_size = 32,
        image_size = 64,
        num_latent_tokens = 2,
        encoder_depth = 1,
        decoder_depth = 1,
        time_block_every = 1,
        attn_heads = 1,
        attn_dim_head = 8
    )

    dynamics = DynamicsWorldModel(
        dim = 16,
        dim_latent = 16,
        num_latent_tokens = 2,
        num_spatial_tokens = 2,
        video_tokenizer = tokenizer,
        num_continuous_actions = 16,
        depth = 1,
        time_block_every = 1,
        attn_heads = 1,
        attn_dim_head = 8
    )

    batch = 2
    time = 4

    video = torch.randn(batch, 3, time, 64, 64)
    actions = torch.randn(batch, time, 16)

    metric = dynamics(
        video = video,
        continuous_actions = actions,
        return_latent_disagreement = True,
        return_latent_disagreement_clip_decoded = clip_decoded
    )

    assert metric.shape == (batch, time)

@param('attn_every', [1, None])
@param('var_len', [False, True])
def test_state_tokenizer(attn_every, var_len):
    from dreamer4.dreamer4 import StateTokenizer

    tokenizer = StateTokenizer(
        dim_state = 17,
        num_latent_tokens = 4,
        dim_latent = 16,
        dim = 32,
        depth = 1,
        attn_every = attn_every,
        attn_heads = 1,
        attn_dim_head = 8,
        mae_fraction = 0.5 if exists(attn_every) else 0.
    )

    batch = 2
    time = 4

    obs = torch.randn(batch, time, 17)
    time_lens = torch.tensor([2, 4]) if var_len else None

    # test training pass
    loss = tokenizer(obs, time_lens = time_lens)
    loss.backward()

    # test tokenize
    latents = tokenizer.tokenize(obs, time_lens = time_lens)
    assert latents.shape == (batch, time, 4, 16)

    # test sequential equivalence

    time_cache = None
    seq_latents = []
    for t in range(time):
        step_time_lens = None
        if exists(time_lens):
            step_time_lens = (time_lens - t).clamp(min = 0, max = 1)

        step_latents, time_cache = tokenizer.tokenize(obs[:, t:t+1], time_cache = time_cache, return_time_cache = True, time_lens = step_time_lens)
        seq_latents.append(step_latents)

    seq_latents = torch.cat(seq_latents, dim = 1)
    assert torch.allclose(latents, seq_latents, atol = 1e-5), "Sequential and parallel tokenization should yield equal latents"

def test_experience_combine_and_unbind():
    from dreamer4.dreamer4 import Experience, combine_experiences

    # Create two individual experiences of different lengths
    exp1 = Experience(
        latents=torch.randn(1, 10, 16),
        rewards=torch.randn(1, 10),
        terminals=torch.zeros(1, dtype=torch.bool),
        lens=torch.tensor([10]),
        is_truncated=torch.tensor([False]),
        episode_return=torch.tensor([5.0])
    )

    exp2 = Experience(
        latents=torch.randn(1, 5, 16),
        rewards=torch.randn(1, 5),
        terminals=torch.ones(1, dtype=torch.bool),
        lens=torch.tensor([5]),
        is_truncated=torch.tensor([True]),
        episode_return=torch.tensor([2.0])
    )

    # Combine them
    combined = combine_experiences([exp1, exp2])

    assert combined.latents.shape == (2, 10, 16)
    assert combined.rewards.shape == (2, 10)
    assert combined.terminals.shape == (2,)
    assert combined.lens.shape == (2,)
    assert combined.is_truncated.shape == (2,)
    assert combined.episode_return.shape == (2,)

    # Unbind them
    unbound_exps = list(combined.unbind())

    assert len(unbound_exps) == 2

    # Check first experience
    assert unbound_exps[0].latents.shape == (1, 10, 16)
    assert unbound_exps[0].rewards.shape == (1, 10)
    assert unbound_exps[0].terminals.shape == (1,)
    assert unbound_exps[0].lens.shape == (1,)
    assert unbound_exps[0].is_truncated.shape == (1,)
    assert unbound_exps[0].episode_return.shape == (1,)
    assert unbound_exps[0].lens.item() == 10

    # Check second experience (should be properly sliced to length 5)
    assert unbound_exps[1].latents.shape == (1, 5, 16)
    assert unbound_exps[1].rewards.shape == (1, 5)
    assert unbound_exps[1].terminals.shape == (1,)
    assert unbound_exps[1].lens.shape == (1,)
    assert unbound_exps[1].is_truncated.shape == (1,)
    assert unbound_exps[1].episode_return.shape == (1,)
    assert unbound_exps[1].lens.item() == 5

    # Check iteration via __iter__
    iter_exps = list(combined)
    assert len(iter_exps) == 2
    assert iter_exps[1].latents.shape == (1, 5, 16)

@param('has_views', [False, True])
@param('use_time_rnn', [False, True])
@param('time_attention_use_pope', [False, True])
def test_dynamics_model_state_sequential_parallel_cache(has_views, use_time_rnn, time_attention_use_pope):
    from dreamer4.dreamer4 import StateTokenizer, DynamicsWorldModel, pack_one
    from einops import rearrange

    tokenizer = StateTokenizer(
        dim_state = 17,
        num_latent_tokens = 4,
        dim_latent = 16,
        dim = 32,
        depth = 1,
        attn_every = 1,
        attn_heads = 1,
        attn_dim_head = 8,
        time_attention_use_pope = time_attention_use_pope
    )

    model = DynamicsWorldModel(
        dim = 32,
        state_tokenizer = tokenizer,
        num_agents = 1,
        dim_latent = 16,
        num_latent_genes = 2,
        num_latent_tokens = 4,
        depth = 2,
        time_block_every = 1,
        attn_heads = 2,
        attn_dim_head = 16,
        use_time_rnn = use_time_rnn,
        num_video_views = 2 if has_views else 1,
        time_attention_use_pope = time_attention_use_pope
    )
    model.eval()

    batch = 2
    time = 4

    state_shape = (batch, *((2,) if has_views else tuple()), time, 17)
    state = torch.randn(*state_shape)

    # parallel pass
    _, (intermediates_parallel, _) = model(
        state = state,
        signal_levels = 1,
        step_sizes = 1,
        return_pred_only = True,
        return_intermediates = True,
        latent_is_noised = True
    )

    agent_embed_parallel = intermediates_parallel.agent

    # sequential pass
    tokenizer_cache = None
    dynamics_cache = None
    agent_embed_sequential = []

    if not has_views:
        state = rearrange(state, 'b ... -> b 1 ...')

    state_packed, unpack_views = pack_one(state, '* t d')

    for t in range(time):
        step_latents_packed, tokenizer_cache = tokenizer(
            state_packed[:, t:t+1, :],
            return_latents = True,
            time_cache = tokenizer_cache,
            return_time_cache = True
        )
        step_latents = unpack_views(step_latents_packed, '* t n d')
        step_latents = rearrange(step_latents, 'b v t n d -> b t v n d')

        _, (intermediates_seq, dynamics_cache) = model(
            latents = step_latents,
            signal_levels = 1,
            step_sizes = 1,
            time_cache = dynamics_cache,
            return_pred_only = True,
            return_intermediates = True,
            latent_is_noised = True,
            latent_has_view_dim = True
        )

        agent_embed_sequential.append(intermediates_seq.agent)

    agent_embed_sequential = torch.cat(agent_embed_sequential, dim = 1)

    assert torch.allclose(agent_embed_parallel, agent_embed_sequential, atol = 1e-4), "Sequential and parallel passes through DynamicsWorldModel with StateTokenizer should yield equal agent embeds"

@param('has_views', [False, True])
@param('use_time_rnn', [False, True])
def test_dynamics_model_concurrent_tokenizers_sequential_parallel_cache(has_views, use_time_rnn):
    from dreamer4.dreamer4 import StateTokenizer, VideoTokenizer, DynamicsWorldModel, pack_one

    state_tokenizer = StateTokenizer(
        dim_state = 17,
        num_latent_tokens = 4,
        dim_latent = 16,
        dim = 32,
        depth = 1,
        attn_every = 1,
        attn_heads = 1,
        attn_dim_head = 8
    )

    video_tokenizer = VideoTokenizer(
        dim = 32,
        dim_latent = 16,
        patch_size = 4,
        image_height = 16,
        image_width = 16,
        num_latent_tokens = 8,
        encoder_depth = 1,
        decoder_depth = 1,
        attn_heads = 1,
        attn_dim_head = 8,
        time_block_every = 1
    )

    model = DynamicsWorldModel(
        dim = 32,
        state_tokenizer = state_tokenizer,
        video_tokenizer = video_tokenizer,
        num_agents = 1,
        dim_latent = 16,
        num_latent_genes = 2,
        num_latent_tokens = 12, # 8 from video + 4 from state
        depth = 2,
        time_block_every = 1,
        attn_heads = 2,
        attn_dim_head = 16,
        use_time_rnn = use_time_rnn,
        num_video_views = 2 if has_views else 1
    )
    model.eval()

    batch = 2
    time = 4

    state_shape = (batch, *((2,) if has_views else tuple()), time, 17)
    state = torch.randn(*state_shape)

    video_shape = (batch, *((2,) if has_views else tuple()), 3, time, 16, 16)
    video = torch.randn(*video_shape)

    # parallel pass
    _, (intermediates_parallel, _) = model(
        state = state,
        video = video,
        signal_levels = 1,
        step_sizes = 1,
        return_pred_only = True,
        return_intermediates = True,
        latent_is_noised = True
    )

    agent_embed_parallel = intermediates_parallel.agent

    video_tokenizer_cache = None
    state_tokenizer_cache = None
    dynamics_cache = None
    agent_embed_sequential = []

    if not has_views:
        state = rearrange(state, 'b ... -> b 1 ...')
        video = rearrange(video, 'b ... -> b 1 ...')

    state_packed, state_unpack_views = pack_one(state, '* t d')
    video_packed, video_unpack_views = pack_one(video, '* c t vh vw')

    for t in range(time):
        state_step = state_packed[:, t:t+1, :]
        video_step = video_packed[:, :, t:t+1, :, :]

        state_latents_packed, state_tokenizer_cache = state_tokenizer(
            state_step,
            return_latents = True,
            time_cache = state_tokenizer_cache,
            return_time_cache = True
        )
        state_latents = state_unpack_views(state_latents_packed, '* t n d')
        state_latents = rearrange(state_latents, 'b v t n d -> b t v n d')

        video_latents_packed, video_tokenizer_cache = video_tokenizer(
            video_step,
            return_latents = True,
            time_cache = video_tokenizer_cache,
            return_time_cache = True
        )
        video_latents = video_unpack_views(video_latents_packed, '* t n d')
        video_latents = rearrange(video_latents, 'b v t n d -> b t v n d')

        step_latents = torch.cat((video_latents, state_latents), dim = -2)

        _, (intermediates_seq, dynamics_cache) = model(
            latents = step_latents,
            signal_levels = 1,
            step_sizes = 1,
            time_cache = dynamics_cache,
            return_pred_only = True,
            return_intermediates = True,
            latent_is_noised = True
        )

        agent_embed_sequential.append(intermediates_seq.agent)

    agent_embed_sequential = torch.cat(agent_embed_sequential, dim = 1)

    assert torch.allclose(agent_embed_parallel, agent_embed_sequential, atol = 1e-4), "Sequential and parallel passes through DynamicsWorldModel with Concurrent Tokenizers should yield equal agent embeds"

@param('use_time_rnn', [False, True])
def test_dynamics_model_all_three_tokenizers_sequential_parallel_cache(use_time_rnn):
    from dreamer4.dreamer4 import AudioTokenizer, StateTokenizer, VideoTokenizer, DynamicsWorldModel, pack_one

    has_views = True

    video_tokenizer = VideoTokenizer(
        dim = 32,
        dim_latent = 16,
        image_size = 16,
        patch_size = 4,
        num_latent_tokens = 4,
        encoder_depth = 1,
        decoder_depth = 1,
        attn_heads = 1,
        attn_dim_head = 8,
        time_block_every = 1
    )

    state_tokenizer = StateTokenizer(
        dim_state = 8,
        dim_latent = 16,
        num_latent_tokens = 1, # as requested
        depth = 1,
        attn_heads = 1,
        attn_dim_head = 8
    )

    audio_tokenizer = AudioTokenizer(
        channels = 2,
        sample_rate = 16000,
        n_fft = 400,
        n_mels = 16,
        hop_length = 160,
        dim = 32,
        dim_latent = 16,
        patch_size = 4,
        num_latent_tokens = 2,
        encoder_depth = 1,
        decoder_depth = 1,
        attn_heads = 1,
        attn_dim_head = 8,
        time_block_every = 1
    )

    model = DynamicsWorldModel(
        dim = 32,
        video_tokenizer = video_tokenizer,
        state_tokenizer = state_tokenizer,
        audio_tokenizer = audio_tokenizer,
        num_agents = 1,
        dim_latent = 16,
        num_latent_genes = 2,
        depth = 2,
        time_block_every = 1,
        attn_heads = 2,
        attn_dim_head = 16,
        use_time_rnn = use_time_rnn,
        num_discrete_actions = 4,
        num_video_views = 2 if has_views else 1
    )
    model.eval()

    batch = 2
    time = 4

    # Video
    video_shape = (batch, *((2,) if has_views else tuple()), 3, time, 16, 16)
    video = torch.randn(*video_shape)

    # State
    state_shape = (batch, *((2,) if has_views else tuple()), time, 8)
    state = torch.randn(*state_shape)

    # Audio
    time_frames = 16
    samples = 2400
    audio_shape = (batch, *((2,) if has_views else tuple()), 2, time, samples)
    audio = torch.randn(*audio_shape)

    # parallel pass
    _, (intermediates_parallel, _) = model(
        video = video,
        state = state,
        audio = audio,
        signal_levels = 1,
        step_sizes = 1,
        return_pred_only = True,
        return_intermediates = True,
        latent_is_noised = True
    )

    agent_embed_parallel = intermediates_parallel.agent

    # sequential pass
    video_tokenizer_cache = None
    state_tokenizer_cache = None
    audio_tokenizer_cache = None
    dynamics_cache = None
    agent_embed_sequential = []

    video_packed, video_unpack_views = pack_one(video, '* c t vh vw')
    state_packed, state_unpack_views = pack_one(state, '* t d')
    audio_packed, audio_unpack_views = pack_one(audio, '* c t s')

    for t in range(time):
        video_step = video_packed[:, :, t:t+1, :, :]
        state_step = state_packed[:, t:t+1, :]
        audio_step = audio_packed[:, :, t:t+1, :]

        # Video latents
        vid_latents_packed, video_tokenizer_cache = video_tokenizer(
            video_step,
            return_latents = True,
            time_cache = video_tokenizer_cache,
            return_time_cache = True
        )
        vid_latents = video_unpack_views(vid_latents_packed, '* t n d')
        vid_latents = rearrange(vid_latents, 'b v t n d -> b t v n d')

        # State latents
        state_latents_packed, state_tokenizer_cache = state_tokenizer(
            state_step,
            return_latents = True,
            time_cache = state_tokenizer_cache,
            return_time_cache = True
        )
        state_latents = state_unpack_views(state_latents_packed, '* t n d')
        state_latents = rearrange(state_latents, 'b v t n d -> b t v n d')

        # Audio latents
        audio_latents_packed, audio_tokenizer_cache = audio_tokenizer(
            audio_step,
            return_latents = True,
            time_cache = audio_tokenizer_cache,
            return_time_cache = True
        )
        audio_latents = audio_unpack_views(audio_latents_packed, '* t n d')
        audio_latents = rearrange(audio_latents, 'b v t n d -> b t v n d')

        # Concat latents
        latents = torch.cat((vid_latents, state_latents, audio_latents), dim = -2)

        _, (intermediates_seq, dynamics_cache) = model(
            latents = latents,
            signal_levels = 1,
            step_sizes = 1,
            time_cache = dynamics_cache,
            return_pred_only = True,
            return_intermediates = True,
            latent_is_noised = True,
            latent_has_view_dim = True
        )

        agent_embed_sequential.append(intermediates_seq.agent)

    agent_embed_sequential = torch.cat(agent_embed_sequential, dim = 1)

    assert torch.allclose(agent_embed_parallel, agent_embed_sequential, atol = 1e-4), "Sequential and parallel passes through DynamicsWorldModel with all 3 Tokenizers should yield equal agent embeds"

    # test generative rl with prompts

    prompt_time = 2
    prompt_video = video[:, :, :, :prompt_time]
    prompt_state = state[:, :, :prompt_time]
    prompt_audio = audio[:, :, :, :prompt_time]

    generated_outputs = model.generate(
        time_steps = 4,
        batch_size = batch,
        num_steps = 2,
        image_height = 16,
        image_width = 16,
        prompt = prompt_video,
        prompt_state = prompt_state,
        prompt_audio = prompt_audio,
        return_for_policy_optimization = True
    )

    assert exists(generated_outputs)

def test_audio_tokenizer_arbitrary_lengths():
    pytest.importorskip('torchaudio')
    from dreamer4.dreamer4 import AudioTokenizer

    common_kwargs = dict(
        dim = 32,
        dim_latent = 16,
        sample_rate = 16000,
        n_fft = 400,
        hop_length = 160,
        n_mels = 16,
        num_latent_tokens = 4,
        image_size = 16,
        patch_size = 4,
        encoder_depth = 1,
        decoder_depth = 1,
        attn_heads = 1,
        attn_dim_head = 8
    )

    tokenizer = AudioTokenizer(**common_kwargs)

    # mel time frames = samples // hop + 1, which is not always divisible by patch_size - the tokenizer must handle any audio length

    for samples in (2400, 2300, 4321, 5000):
        audio = torch.randn(2, 1, samples)

        loss = tokenizer(audio)
        assert torch.isfinite(loss), f'loss should be finite for {samples} samples'

        latents = tokenizer(audio, return_latents = True)
        recon = tokenizer.decode(latents, audio_len = samples)
        assert recon.shape == audio.shape, (recon.shape, audio.shape)

    # flow decoder path

    flow_tokenizer = AudioTokenizer(**common_kwargs, flow_noise_std = 1., decoder_flow_steps = 4)

    audio = torch.randn(2, 1, 2300)

    loss = flow_tokenizer(audio)
    assert torch.isfinite(loss)

    latents = flow_tokenizer(audio, return_latents = True)
    recon = flow_tokenizer.decode(latents, audio_len = 2300)
    assert recon.shape == audio.shape

    recon, recons_across_steps = flow_tokenizer.decode(latents, audio_len = 2300, return_recons_across_steps = True)
    assert recon.shape == audio.shape
    assert all([r.shape == audio.shape for r in recons_across_steps])

    # stereo audio

    stereo_tokenizer = AudioTokenizer(channels = 2, **common_kwargs)

    stereo_audio = torch.randn(2, 2, 4321)
    loss = stereo_tokenizer(stereo_audio)
    assert torch.isfinite(loss)

    recon = stereo_tokenizer.decode(stereo_tokenizer(stereo_audio, return_latents = True), audio_len = 4321)
    assert recon.shape == stereo_audio.shape

    # the default lpips loss (vgg) assumes 3 channel rgb input, so it cannot be used for audio - it must be explicitly disabled, unless a custom lpips network is passed in

    with pytest.raises(AssertionError):
        AudioTokenizer(**common_kwargs, lpips_loss_weight = 0.2)

    custom_tokenizer = AudioTokenizer(
        **common_kwargs,
        lpips_loss_weight = 0.2,
        lpips_loss_network = torch.nn.Identity()
    )

    assert custom_tokenizer.has_lpips_loss

def test_combine_experiences_with_different_lens():
    from dreamer4.dreamer4 import Experience, Actions, combine_experiences

    def make_exp(time, rewards = 'default'):
        return Experience(
            latents = torch.randn(2, time, 3, 8),
            rewards = torch.randn(2, time) if rewards == 'default' else rewards,
            actions = Actions(
                discrete = torch.randint(0, 3, (2, time, 1)),
                continuous = torch.randn(2, time, 1)
            ),
            values = torch.randn(2, time),
            step_size = 1,
            agent_index = 0
        )

    combined = combine_experiences([make_exp(4), make_exp(6)])

    assert combined.latents.shape == (4, 6, 3, 8)
    assert combined.rewards.shape == (4, 6)
    assert combined.actions.discrete.shape == (4, 6, 1)
    assert combined.actions.continuous.shape == (4, 6, 1)
    assert combined.lens.tolist() == [4, 4, 6, 6]
    assert combined.is_truncated.tolist() == [True, True, True, True]

    # a field that is a tensor in one experience and None in another should raise a clean assertion error

    with pytest.raises(AssertionError):
        combine_experiences([make_exp(4), make_exp(4, rewards = None)])

def test_self_flow():
    from dreamer4 import DynamicsWorldModel, SelfFlow

    model = DynamicsWorldModel(
        dim = 16,
        dim_latent = 8,
        num_latent_tokens = 4,
        num_spatial_tokens = 4,
        depth = 4,
        attn_heads = 2,
        attn_dim_head = 8,
        num_discrete_actions = 2
    )

    self_flow = SelfFlow(model)

    # no duplicate online_model keys in state_dict

    assert not any('online_model' in k for k in self_flow.state_dict().keys())

    self_flow.train()

    batch = dict(
        latents = torch.randn(2, 5, 4, 8),
        discrete_actions = torch.randint(0, 2, (2, 5, 1)),
        lens = torch.tensor([3, 5])
    )

    loss, breakdown = self_flow(**batch, return_loss_breakdown = True)
    assert torch.allclose(loss, breakdown.model_loss + breakdown.repr_loss * self_flow.repr_loss_weight)

    loss.backward()

    assert any(exists(p.grad) for p in self_flow.projector.parameters())
    assert any(exists(p.grad) for p in self_flow.student_predict_head.parameters())
    assert all(not exists(p.grad) for p in self_flow.teacher_model.ema_model.parameters())
    assert self_flow.model.training

    self_flow.post_training_step_update()

@param('depth,expected', [
    (2, (0, 1)),
    (6, (1, 3)),
    (12, (3, 7)),
    (28, (7, 19)),
])
def test_self_flow_default_align_layers_match_paper_ratios(depth, expected):
    from dreamer4 import DynamicsWorldModel, SelfFlow

    model = DynamicsWorldModel(
        dim = 16,
        dim_latent = 8,
        num_latent_tokens = 2,
        num_spatial_tokens = 2,
        depth = depth,
        attn_heads = 2,
        attn_dim_head = 8
    )

    self_flow = SelfFlow(model)
    assert (self_flow.student_align_layer, self_flow.teacher_align_layer) == expected

def test_self_flow_align_layer_validation_and_logit_normal():
    from dreamer4 import DynamicsWorldModel, SelfFlow, logit_normal_schedule

    torch.manual_seed(0)
    times = logit_normal_schedule((100_000,), loc = 0.0, scale = 1.0)

    assert abs(times.mean().item() - 0.5) < 0.01
    assert abs(times.std().item() - 0.208) < 0.01
    assert logit_normal_schedule((100_000,), loc = 1.0, scale = 1.0).mean().item() < 0.35

    model = DynamicsWorldModel(
        dim = 16,
        dim_latent = 8,
        num_latent_tokens = 2,
        num_spatial_tokens = 2,
        depth = 6,
        attn_heads = 2,
        attn_dim_head = 8
    )

    self_flow = SelfFlow(
        model,
        student_align_layer = 0.2,
        teacher_align_layer = 0.8,
        schedule_fn = logit_normal_schedule
    )

    assert (self_flow.student_align_layer, self_flow.teacher_align_layer) == (0, 4)

    loss = self_flow(latents = torch.randn(2, 3, 2, 8))
    assert torch.isfinite(loss)

    with pytest.raises(AssertionError):
        SelfFlow(model, student_align_layer = 0.7, teacher_align_layer = 0.3)

    with pytest.raises(AssertionError):
        SelfFlow(model, student_align_layer = 0.0, teacher_align_layer = 0.7)

    with pytest.raises(AssertionError):
        SelfFlow(model, student_align_layer = 0.3, teacher_align_layer = 1.2)

def test_self_flow_dual_timestep_invariants():
    from dreamer4 import DynamicsWorldModel, SelfFlow

    torch.manual_seed(0)

    model = DynamicsWorldModel(
        dim = 16,
        dim_latent = 8,
        num_latent_tokens = 8,
        num_spatial_tokens = 8,
        num_register_tokens = 6,
        depth = 4,
        attn_heads = 2,
        attn_dim_head = 8,
        prob_shortcut_train = 0.5,
        use_loss_normalization = True
    )

    self_flow = SelfFlow(model, mask_ratio = 0.25, repr_loss_weight = 0.8)
    ema_teacher = self_flow.teacher_model.ema_model

    captured = {}
    orig_student_forward = model.forward
    orig_teacher_forward = ema_teacher.forward
    orig_projector_forward = self_flow.projector.forward

    def record_student(**kwargs):
        captured.update(
            student_levels = kwargs['signal_levels'].clone(),
            student_noise = kwargs['noise'].clone()
        )
        return orig_student_forward(**kwargs)

    def record_teacher(**kwargs):
        captured.update(
            teacher_levels = kwargs['signal_levels'].clone(),
            teacher_noise = kwargs['noise'].clone(),
            teacher_training = ema_teacher.training,
            teacher_pred_only = kwargs.get('return_pred_only')
        )
        return orig_teacher_forward(**kwargs)

    def record_projector(tokens):
        captured['projector_shape'] = tuple(tokens.shape)
        return orig_projector_forward(tokens)

    model.forward = record_student
    ema_teacher.forward = record_teacher
    self_flow.projector.forward = record_projector

    teacher_norm_before = ema_teacher.flow_loss_normalizer.exp_avg_sq.clone()
    self_flow.train()
    ema_teacher.train()

    loss = self_flow(latents = torch.randn(4, 3, 8, 8))
    loss.backward()

    # student gets 4d per-token levels; teacher gets strictly cleaner 2d uniform levels

    student_levels = captured['student_levels']
    teacher_levels = captured['teacher_levels']
    teacher_levels_expanded = rearrange(teacher_levels, 'b t -> b t 1 1')

    assert student_levels.shape == (4, 3, 1, 8)
    assert teacher_levels.shape == (4, 3)
    assert (student_levels <= teacher_levels_expanded).all()
    assert (student_levels < teacher_levels_expanded).any()

    # shared base noise, eval-mode return_pred_only teacher, no loss normalizer mutation

    assert torch.equal(captured['student_noise'], captured['teacher_noise'])
    assert captured['teacher_training'] is False
    assert captured['teacher_pred_only'] is True
    assert torch.equal(ema_teacher.flow_loss_normalizer.exp_avg_sq, teacher_norm_before)

    # only spatial flow tokens (8) are aligned, excluding flow_token, registers (6), and agent token (1)

    assert captured['projector_shape'] == (4, 3, 8, 16)

@param('pred_orig_latent', (True, False))
@param('prob_shortcut_train', (0., 1.))
@param('dim_proprio', (None, 4))
@param('num_spatial_tokens', (4, 2))
def test_self_flow_variants(pred_orig_latent, prob_shortcut_train, dim_proprio, num_spatial_tokens):
    from dreamer4 import DynamicsWorldModel, SelfFlow

    model = DynamicsWorldModel(
        dim = 16,
        dim_latent = 8,
        dim_proprio = dim_proprio,
        num_latent_tokens = 4,
        num_spatial_tokens = num_spatial_tokens,
        depth = 4,
        attn_heads = 2,
        attn_dim_head = 8,
        pred_orig_latent = pred_orig_latent,
        prob_shortcut_train = prob_shortcut_train,
        use_loss_normalization = True
    )

    self_flow = SelfFlow(model, mask_ratio = 0.25, repr_loss_weight = 0.8)
    kwargs = dict(latents = torch.randn(2, 3, 4, 8))

    if exists(dim_proprio):
        kwargs['proprio'] = torch.randn(2, 3, dim_proprio)

    # eq (7) - flow loss only at d_min, shortcut loss only for d > d_min, inactive normalizer EMA untouched

    flow_ema = model.flow_loss_normalizer.exp_avg_sq.clone()
    shortcut_ema = model.shortcut_flow_loss_normalizer.exp_avg_sq.clone()

    _, losses = model(**kwargs, return_all_losses = True)
    is_shortcut = prob_shortcut_train == 1.

    assert (losses.flow.item() == 0.) == is_shortcut
    assert (losses.shortcut.item() > 0.) == is_shortcut
    assert torch.equal(model.flow_loss_normalizer.exp_avg_sq, flow_ema) == is_shortcut
    assert torch.equal(model.shortcut_flow_loss_normalizer.exp_avg_sq, shortcut_ema) != is_shortcut

    loss, breakdown = self_flow(**kwargs, return_loss_breakdown = True)
    assert torch.isfinite(loss) and torch.isfinite(breakdown.repr_loss)
    loss.backward()

    if is_shortcut:
        assert model.step_size_embed.weight.grad[1:].abs().sum() > 0.

    # baseline mode (mask_ratio = 0, repr_loss_weight = 0) yields exact zero repr_loss

    baseline = SelfFlow(model, mask_ratio = 0.0, repr_loss_weight = 0.0)
    _, baseline_breakdown = baseline(**kwargs, return_loss_breakdown = True)
    assert baseline_breakdown.repr_loss.item() == 0.

def test_actor_spr_and_tokenizer_parameters():
    from dreamer4.dreamer4 import DynamicsWorldModel, StateTokenizer

    state_tokenizer = StateTokenizer(dim_state = 8, num_latent_tokens = 2, dim_latent = 8, dim = 16, depth = 1, attn_heads = 1, attn_dim_head = 8)
    model = DynamicsWorldModel(dim = 16, dim_latent = 8, state_tokenizer = state_tokenizer, copy_state_tokenizer = False, num_latent_tokens = 2, num_spatial_tokens = 2, depth = 1, attn_heads = 2, attn_dim_head = 8, num_discrete_actions = 4, actor_spr = True)

    policy_params, agent_params, wm_params = model.policy_head_parameters(), model.agent_parameters(), model.world_model_parameters()

    assert len(policy_params) == len(set(policy_params))
    assert len(agent_params) == len(set(agent_params))

    embed_params = set(model.action_embedder.embed_parameters())
    assert embed_params.isdisjoint(policy_params) and embed_params.issubset(wm_params)
    assert set(state_tokenizer.parameters()).isdisjoint(model.parameters())

def test_latent_disagreement_with_aux_image_encoder():
    from torch import nn
    from einops.layers.torch import Rearrange
    from dreamer4.dreamer4 import VideoTokenizer, DynamicsWorldModel

    video_tokenizer = VideoTokenizer(dim = 16, dim_latent = 8, patch_size = 8, image_size = 16, num_latent_tokens = 4, encoder_depth = 1, decoder_depth = 1, attn_heads = 1, attn_dim_head = 8)
    aux_encoder = nn.Sequential(Rearrange('b c t (n p) w -> b t n (c p w)', n = 2), nn.Linear(3 * 8 * 16, 8))
    model = DynamicsWorldModel(dim = 16, dim_latent = 8, video_tokenizer = video_tokenizer, aux_image_encoder = aux_encoder, num_latent_tokens = 6, num_spatial_tokens = 2, depth = 1, attn_heads = 2, attn_dim_head = 8, num_continuous_actions = 2)

    disagreement = model(video = torch.randn(2, 3, 3, 16, 16), continuous_actions = torch.randn(2, 3, 2), return_latent_disagreement = True)
    assert disagreement.shape == (2, 3)

@param('use_pope', (False, True))
@param('step', (1, 2))
def test_transformer_sequential_parallel_cache(use_pope, step):
    from dreamer4.dreamer4 import Transformer

    if use_pope and step > 1:
        pytest.skip('non-fused flash_attn_with_pope masks chunked decoding top-left aligned (upstream PoPE_pytorch)')

    transformer = Transformer(dim = 16, depth = 1, heads = 2, dim_head = 8, attn_every = 1, use_pope = use_pope, use_rotary = not use_pope).eval()
    x = torch.randn(2, 4, 16)

    cache, seq_outs = None, []
    for i in range(0, x.shape[1], step):
        out_t, cache = transformer(x[:, i:(i + step)], time_cache = cache, return_time_cache = True)
        seq_outs.append(out_t)
    assert torch.allclose(transformer(x), torch.cat(seq_outs, dim = 1), atol = 1e-5)

@param('pred_orig_latent', (True, False))
def test_hallucination_signals_e2e(pred_orig_latent):
    from dreamer4 import (
        VideoTokenizer,
        StateTokenizer,
        DynamicsWorldModel,
        HallucinationSignals,
        HallucinationEstimator,
        register_hallucination_signal
    )
    from dreamer4.hallucination import latent_rms

    torch.manual_seed(0)

    tokenizer = VideoTokenizer(dim = 16, dim_latent = 8, patch_size = 8, image_size = 16, num_latent_tokens = 2, encoder_depth = 1, decoder_depth = 1, time_block_every = 1, attn_heads = 2, attn_dim_head = 8, lpips_loss_weight = 0.)
    model_kwargs = dict(dim = 16, dim_latent = 8, max_steps = 8, num_latent_tokens = 2, num_spatial_tokens = 2, num_register_tokens = 1, num_discrete_actions = 4, depth = 1, time_block_every = 1, attn_heads = 2, attn_dim_head = 8)
    model = DynamicsWorldModel(**model_kwargs, video_tokenizer = tokenizer, pred_orig_latent = pred_orig_latent)

    assert not [k for k in model.state_dict() if 'hallucination' in k or 'motion' in k]

    video = torch.rand(2, 3, 2, 16, 16)
    actions = torch.randint(0, 4, (2, 3, 1))

    pred_latents, signals = model.compute_hallucination_signals(
        prompt = video,
        discrete_actions = actions,
        horizon = 2,
        num_steps = 4,
        num_seeds = 3,
        signal_weights = (0.5, 1.0, 2.0),
        update_running_motion = True,
        return_pred_latents = True
    )

    assert isinstance(signals, HallucinationSignals) and pred_latents.shape == (2, 2, 1, 2, 8)
    assert all(v.shape == (2, 2) and torch.isfinite(v).all() and (v >= 0.).all() for v in signals.tensors())

    expected = 0.5 * signals.tokenizer_residual_norm + 1.0 * signals.flow_instability_norm + 2.0 * signals.inter_seed_variance_norm
    assert torch.allclose(signals.score, expected, atol = 1e-5)
    assert model.hallucination.has_running_motion
    assert model.hallucination.sync_motion_from_videos(model, torch.rand(2, 3, 3, 16, 16)).item() > 0.

    # action-shuffle diagnostic

    latents = torch.randn(4, 4, 2, 8).tanh()
    same_ratio = model.action_shuffle_ratio(latents = latents, discrete_actions = torch.zeros(4, 4, 1, dtype = torch.long))
    varied_ratio = model.action_shuffle_ratio(latents = latents, discrete_actions = torch.randint(0, 4, (4, 4, 1)))
    assert torch.allclose(same_ratio, torch.tensor(1.), atol = 1e-5) and varied_ratio.item() > 0.

    # state tokenizer disagreement & researcher-extensible custom signals (decorator + plain callable)

    state_tokenizer = StateTokenizer(dim_state = 6, dim = 16, dim_latent = 8, num_latent_tokens = 2, depth = 1, attn_every = 1, attn_heads = 2, attn_dim_head = 8)
    state_model = DynamicsWorldModel(**model_kwargs, state_tokenizer = state_tokenizer)
    state = torch.randn(2, 3, 6)
    state_mse = state_model(state = state, return_latent_disagreement = True)
    state_rms = state_model(state = state, return_latent_disagreement = True, return_latent_disagreement_rms = True)
    assert state_mse.shape == (2, 3) and torch.allclose(state_rms, state_mse.sqrt(), atol = 1e-6)

    @register_hallucination_signal('substep_spread', needs_substeps = True)
    def substep_spread(model, trace):
        return latent_rms(trace.step_preds[-1] - trace.step_preds[0])

    custom_estimator = HallucinationEstimator(signals = ('substep_spread',)).register_signal(
        'latent_norm', lambda model, trace: latent_rms(trace.denoised_latent)
    )
    custom_model = DynamicsWorldModel(**model_kwargs, video_tokenizer = tokenizer, hallucination = custom_estimator)
    custom_signals = custom_model.compute_hallucination_signals(prompt = video, discrete_actions = actions, horizon = 2, num_steps = 4, num_seeds = 2, signal_weights = dict(substep_spread = 0.5, latent_norm = 1.), compute_all = False)
    assert custom_signals.tokenizer_residual is None
    assert custom_signals.substep_spread.shape == (2, 2) and custom_signals.latent_norm.shape == (2, 2)
    assert torch.allclose(custom_signals.score, 0.5 * custom_signals.substep_spread_norm + custom_signals.latent_norm_norm, atol = 1e-5)

def test_curiosity_imagination_rl_and_replay_e2e(tmp_path):
    from dreamer4 import VideoTokenizer, DynamicsWorldModel
    from dreamer4.dreamer4 import Experience, combine_experiences

    torch.manual_seed(0)

    tokenizer = VideoTokenizer(dim = 16, dim_latent = 8, patch_size = 8, image_size = 16, num_latent_tokens = 2, encoder_depth = 1, decoder_depth = 1, time_block_every = 1, attn_heads = 2, attn_dim_head = 8, lpips_loss_weight = 0.)
    model = DynamicsWorldModel(dim = 16, dim_latent = 8, max_steps = 8, num_latent_tokens = 2, num_spatial_tokens = 2, num_register_tokens = 1, video_tokenizer = tokenizer, num_discrete_actions = 4, predict_terminals = False, depth = 1, time_block_every = 1, attn_heads = 2, attn_dim_head = 8)

    prompt_latents = torch.randn(2, 2, 1, 2, 8).tanh()
    prompt_actions = torch.randint(0, 4, (2, 2, 1))

    dreams = model.generate(
        time_steps = 6,
        num_steps = 4,
        batch_size = 2,
        prompt_latents = prompt_latents,
        prompt_discrete_actions = prompt_actions,
        return_decoded_video = False,
        return_for_policy_optimization = True,
        return_hallucination_signals = True,
        num_denoising_seeds = 2,
        curiosity_reward_weights = (0.5, 0.5, 0.5),
        curiosity_replaces_reward = True
    )

    assert isinstance(dreams, Experience) and exists(dreams.hallucination_signals)
    assert torch.allclose(dreams.rewards[:, 2:], dreams.hallucination_signals.score[:, 2:], atol = 1e-5)
    assert dreams.trim_prompt().hallucination_signals.score.shape == (2, 4)
    assert combine_experiences(dreams.unbind()).hallucination_signals.score.shape == (2, 6)

    buffer = Experience.create_memmap_replay_buffer(dreams, str(tmp_path / 'buf'), max_episodes = 4, max_timesteps = 8)
    dreams.add_to_memmap_buffer(buffer)
    loaded = Experience.from_buffer_dict(buffer.sample(batch_size = 2, timestep_level = False))
    assert exists(loaded.hallucination_signals) and loaded.hallucination_signals.score.shape[0] == 2

    shared = model.generate(time_steps = 4, num_steps = 2, batch_size = 4, prompt_latents = prompt_latents.repeat(2, 1, 1, 1, 1), prompt_discrete_actions = prompt_actions.repeat(2, 1, 1), share_noise_groups = 4, num_denoising_seeds = 1, return_decoded_video = False)
    assert shared.shape == (4, 4, 2, 8)

    policy_loss, value_loss = model.learn_from_experience(dreams, only_learn_policy_value_heads = True)
    (policy_loss + value_loss).backward()
    assert torch.isfinite(policy_loss) and torch.isfinite(value_loss)

@param('action_space', ('discrete', 'multi_discrete', 'continuous'))
def test_curiosity_exploration_e2e(action_space):
    from dreamer4 import VideoTokenizer, DynamicsWorldModel
    from dreamer4.mocks import MockEnv

    torch.manual_seed(0)

    tokenizer = VideoTokenizer(dim = 16, dim_latent = 8, patch_size = 8, image_size = 16, num_latent_tokens = 2, encoder_depth = 1, decoder_depth = 1, time_block_every = 1, attn_heads = 2, attn_dim_head = 8, lpips_loss_weight = 0.)

    action_kwargs = dict(
        discrete = dict(num_discrete_actions = 4),
        multi_discrete = dict(num_discrete_actions = (3, 2)),
        continuous = dict(num_discrete_actions = 0, num_continuous_actions = 2)
    )[action_space]

    model = DynamicsWorldModel(dim = 16, dim_latent = 8, max_steps = 8, num_latent_tokens = 2, num_spatial_tokens = 2, num_register_tokens = 1, video_tokenizer = tokenizer, depth = 1, time_block_every = 1, attn_heads = 2, attn_dim_head = 8, **action_kwargs)

    selected, scores = model.curiosity_plan(torch.randn(2, 1, 1, 2, 8).tanh(), horizon = 2, num_candidates = 8, num_steps = 2, num_seeds = 2, cem_iters = 2, return_scores = True)
    assert scores.shape == (2,) and torch.isfinite(scores).all()

    if action_space == 'continuous':
        assert selected.continuous.shape == (2, 2, 2) and (selected.continuous >= 0.).all() and (selected.continuous <= 1.).all()
    else:
        assert selected.discrete.shape == (2, 2, 1 if action_space == 'discrete' else 2)

    if action_space != 'discrete':
        return

    mock_env = MockEnv((16, 16), vectorized = False, num_envs = 1, terminate_after_step = 4)

    exp_mpc = model.interact_with_env(mock_env, max_timesteps = 4, env_is_vectorized = False, curiosity_explore = True, curiosity_replan_every = 2, curiosity_epsilon = 0.1, curiosity_plan_kwargs = dict(horizon = 2, num_candidates = 8, num_steps = 2, num_seeds = 2))
    assert exp_mpc.actions.discrete.shape[1] >= 4

    exp_bonus = model.interact_with_env(mock_env, max_timesteps = 4, env_is_vectorized = False, curiosity_bonus_weights = (1., 1., 1.), curiosity_bonus_replaces_reward = True, curiosity_bonus_kwargs = dict(num_steps = 2, num_seeds = 2))
    assert torch.allclose(exp_bonus.rewards[:, :4], exp_bonus.hallucination_signals.score[:, :4], atol = 1e-5)

    policy_loss, value_loss = model.learn_from_experience(exp_bonus)
    (policy_loss + value_loss).backward()
    assert torch.isfinite(policy_loss) and torch.isfinite(value_loss)
