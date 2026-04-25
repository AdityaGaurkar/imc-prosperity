# Round 3 Objectives

## Scope

Trade these products:

- `HYDROGEL_PACK`
- `VELVETFRUIT_EXTRACT`
- `VEV_4000`
- `VEV_4500`
- `VEV_5000`
- `VEV_5100`
- `VEV_5200`
- `VEV_5300`
- `VEV_5400`
- `VEV_5500`
- `VEV_6000`
- `VEV_6500`

Round-3 constraints:

- `HYDROGEL_PACK` position limit: `200`
- `VELVETFRUIT_EXTRACT` position limit: `200`
- Each `VELVETFRUIT_EXTRACT_VOUCHER` position limit: `300`
- Voucher time to expiry in round 3: `5` trading days

## Part 1: Delta-1 Logic

Primary delta-1 logic should trade `VELVETFRUIT_EXTRACT`.

Required components:

- Track price history
- Compute log returns
- Maintain EWMA volatility estimate
- Add alpha from mean reversion
- Add alpha from order book imbalance
- Add alpha from momentum

Secondary delta-1 logic can also trade `HYDROGEL_PACK` with simpler fair-value logic.

## Part 2: Voucher Logic

Use `VELVETFRUIT_EXTRACT` as the underlying input for all vouchers.

Required components:

- Read voucher order book inputs
- Use volatility estimated from Part 1
- Price each voucher with Black-Scholes
- Detect mispricing between fair value and market price
- Trade only when the edge clears transaction noise and spread
- Hedge voucher delta with `VELVETFRUIT_EXTRACT`
- Enforce product-level and portfolio-level position limits
