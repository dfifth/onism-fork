"""Long prompts on hosted models are priced by each provider's own prompt-length terms."""
def test_providers_long_context_terms_price_long_prompts_the_public_list_leaves_open():
    from onism import advisor_hardware as hw, advisor_catalog, portfolio
    from onism.logs import Call
    cat = hw.extended(advisor_catalog.load())
    long = Call(call_id="1", model="x", system="", prompt="p", messages=(("user", "p"),), output="ok", input_tokens=300_000,
                output_tokens=1_000, timestamp=0., workflow="agent-tool", accepted=None, cached_tokens=290_000)
    flat = cat["z-ai/glm-5.2"]
    assert flat["long_context_flat"] and portfolio.price(long, flat, True) is not None   # one price across the window
    sol = cat["openai/gpt-5.6-sol"]   # over 272K input tokens: 2x input, 1.5x output for the whole request
    assert sol["tier_start"] == 272000 and sol["over_tier"]["input"] == 2 * sol["input"]
    assert abs(portfolio.price(long, sol, True) - (10_000 * 10 + 290_000 * 1.0 + 1_000 * 45) / 1e6) < 1e-9
    m3 = cat["minimax/minimax-m3"]    # tiered only above 512k: a 300K prompt pays the base price
    assert m3["tier_start"] == 512000 and portfolio.price(long, m3, True) == (10_000 * .3 + 290_000 * .06 + 1_000 * 1.2) / 1e6
