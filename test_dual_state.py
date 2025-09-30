#!/usr/bin/env python3

import torch
from lerobot.common.policies.pi0.modeling_pi0 import PI0FlowMatching
from lerobot.common.policies.pi0.configuration_pi0 import PI0Config

def test_dual_state_processing():
    """Test the dual state processing functionality"""
    
    # Create a simple config for testing
    config = PI0Config(
        max_state_dim=10,
        max_action_dim=7,
        n_action_steps=5,
        proj_width=64,
        num_steps=10,
        use_cache=True,
        freeze_vision_encoder=True,
        train_expert_only=True,
        attention_implementation="flash_attention_2"
    )
    
    # Create the model
    model = PI0FlowMatching(config)
    
    # Create dummy data
    batch_size = 2
    device = torch.device("cpu")
    
    # Create two different states
    state1 = torch.randn(batch_size, config.max_state_dim, device=device)
    state2 = torch.randn(batch_size, config.max_state_dim, device=device)
    
    # Create dummy prefix data (simplified for testing)
    prefix_pad_masks = torch.ones(batch_size, 10, dtype=torch.bool, device=device)
    past_key_values = None  # Simplified for testing
    
    # Create dummy x_t and timestep
    x_t = torch.randn(batch_size, config.n_action_steps, config.max_action_dim, device=device)
    timestep = torch.tensor([0.5, 0.5], device=device)
    
    print("Testing dual state processing...")
    print(f"State1 shape: {state1.shape}")
    print(f"State2 shape: {state2.shape}")
    print(f"x_t shape: {x_t.shape}")
    
    # Test the dual state processing
    try:
        v_t1, v_t2 = model.denoise_step(
            state=(state1, state2),
            prefix_pad_masks=prefix_pad_masks,
            past_key_values=past_key_values,
            x_t=x_t,
            timestep=timestep
        )
        
        print(f"Success! v_t1 shape: {v_t1.shape}")
        print(f"Success! v_t2 shape: {v_t2.shape}")
        print(f"v_t1 and v_t2 are different: {not torch.allclose(v_t1, v_t2)}")
        
    except Exception as e:
        print(f"Error during dual state processing: {e}")
        import traceback
        traceback.print_exc()
    
    # Test single state processing (original functionality)
    print("\nTesting single state processing...")
    try:
        v_t_single = model.denoise_step(
            state=state1,
            prefix_pad_masks=prefix_pad_masks,
            past_key_values=past_key_values,
            x_t=x_t,
            timestep=timestep
        )
        
        print(f"Success! v_t_single shape: {v_t_single.shape}")
        
    except Exception as e:
        print(f"Error during single state processing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_dual_state_processing() 