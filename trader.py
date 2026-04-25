from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

try:
    from datamodel import Order, OrderDepth, TradingState
except ImportError:
    @dataclass
    class Order:
        symbol: str
        price: int
        quantity: int

    @dataclass
    class OrderDepth:
        buy_orders: Dict[int, int]
        sell_orders: Dict[int, int]

    @dataclass
    class TradingState:
        timestamp: int
        traderData: str
        order_depths: Dict[str, OrderDepth]
        position: Dict[str, int]
        listings: Dict[str, Any] = field(default_factory=dict)


HYDROGEL_PACK = "HYDROGEL_PACK"
VELVETFRUIT_EXTRACT = "VELVETFRUIT_EXTRACT"
VOUCHERS = (
    "VEV_4000",
    "VEV_4500",
    "VEV_5000",
    "VEV_5100",
    "VEV_5200",
    "VEV_5300",
    "VEV_5400",
    "VEV_5500",
    "VEV_6000",
    "VEV_6500",
)
STRIKES = {
    "VEV_4000": 4000.0,
    "VEV_4500": 4500.0,
    "VEV_5000": 5000.0,
    "VEV_5100": 5100.0,
    "VEV_5200": 5200.0,
    "VEV_5300": 5300.0,
    "VEV_5400": 5400.0,
    "VEV_5500": 5500.0,
    "VEV_6000": 6000.0,
    "VEV_6500": 6500.0,
}
POSITION_LIMITS = {
    HYDROGEL_PACK: 200,
    VELVETFRUIT_EXTRACT: 200,
    **{voucher: 300 for voucher in VOUCHERS},
}
TIME_TO_EXPIRY = 5.0 / 252.0


@dataclass
class ProductState:
    prices: List[float] = field(default_factory=list)
    returns: List[float] = field(default_factory=list)
    ewma_var: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prices": self.prices[-80:],
            "returns": self.returns[-80:],
            "ewma_var": self.ewma_var,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ProductState":
        return cls(
            prices=list(payload.get("prices", []))[-80:],
            returns=list(payload.get("returns", []))[-80:],
            ewma_var=float(payload.get("ewma_var", 0.0)),
        )


@dataclass
class OptionQuote:
    symbol: str
    strike: float
    mid: float
    bid: int
    ask: int
    bid_volume: int
    ask_volume: int


class BlackScholes:
    @staticmethod
    def norm_cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    def price_call(self, spot: float, strike: float, vol: float, tte: float) -> float:
        if spot is None or spot <= 0:
            return 0.0
        if strike <= 0:
            return 0.0
        if vol <= 1e-6 or tte <= 1e-6:
            return max(spot - strike, 0.0)
        vol = max(vol, 0.01)
        tte = max(tte, 1e-3)
        sigma_t = vol * math.sqrt(tte)
        if sigma_t <= 1e-6:
            return max(spot - strike, 0.0)
        d1 = (math.log(spot / strike) + 0.5 * vol * vol * tte) / sigma_t
        d2 = d1 - sigma_t
        return spot * self.norm_cdf(d1) - strike * self.norm_cdf(d2)

    def call_delta(self, spot: float, strike: float, vol: float, tte: float) -> float:
        if tte <= 0 or vol <= 0:
            return 1.0 if spot > strike else 0.0
        sigma_t = vol * math.sqrt(tte)
        if sigma_t <= 0:
            return 0.0
        d1 = (math.log(spot / strike) + 0.5 * vol * vol * tte) / sigma_t
        return self.norm_cdf(d1)

    def implied_vol_call(self, price: float, spot: float, strike: float, tte: float) -> Optional[float]:
        if price is None or price < 0:
            return None
        if spot is None or spot <= 0 or strike <= 0 or tte <= 1e-6:
            return None

        intrinsic = max(spot - strike, 0.0)
        if price <= intrinsic + 1e-6:
            return 0.01
        if price >= spot:
            return None

        low = 0.01
        high = 1.50
        while high < 5.0 and self.price_call(spot, strike, high, tte) < price:
            high *= 1.5
        if self.price_call(spot, strike, high, tte) < price:
            return None

        for _ in range(40):
            mid = 0.5 * (low + high)
            guess = self.price_call(spot, strike, mid, tte)
            if guess < price:
                low = mid
            else:
                high = mid
        return 0.5 * (low + high)


class Trader:
    def __init__(self) -> None:
        self.bs = BlackScholes()
        self.ewma_alpha = 0.20
        self.min_var = 0.000001
        self.default_ann_vol = 0.35
        self.max_option_gross = 220
        self.smile_ridge = 0.35

    def run(self, state: TradingState):
        orders: Dict[str, List[Order]] = {product: [] for product in state.order_depths}
        persisted = self._load_state(state.traderData)

        velvet_depth = state.order_depths.get(VELVETFRUIT_EXTRACT)
        hydrogel_depth = state.order_depths.get(HYDROGEL_PACK)
        velvet_mid = self._mid_price(velvet_depth)
        hydrogel_mid = self._mid_price(hydrogel_depth)

        if velvet_mid is not None:
            self._update_product_state(persisted["velvet"], velvet_mid)
        if hydrogel_mid is not None:
            self._update_product_state(persisted["hydrogel"], hydrogel_mid)

        velvet_option_delta = 0.0
        option_exposure = sum(abs(state.position.get(symbol, 0)) for symbol in VOUCHERS)

        if velvet_depth is not None and velvet_mid is not None:
            velvet_orders, velvet_option_delta = self._trade_velvet_and_vouchers(
                state=state,
                persisted=persisted["velvet"],
                velvet_depth=velvet_depth,
                velvet_mid=velvet_mid,
                option_exposure=option_exposure,
            )
            for product, product_orders in velvet_orders.items():
                orders[product].extend(product_orders)

        trader_data = self._dump_state(persisted)
        return orders, 0, trader_data

    def _trade_velvet_and_vouchers(
        self,
        state: TradingState,
        persisted: ProductState,
        velvet_depth: OrderDepth,
        velvet_mid: float,
        option_exposure: int,
    ) -> Tuple[Dict[str, List[Order]], float]:
        orders: Dict[str, List[Order]] = {}
        ann_vol = self._annualized_vol(persisted)
        fair_spot = velvet_mid
        if fair_spot is None or fair_spot <= 0:
            return orders, 0.0

        option_quotes: List[Tuple[OptionQuote, float, float, float]] = []
        for voucher in VOUCHERS:
            depth = state.order_depths.get(voucher)
            if depth is None:
                continue
            quote = self._option_quote(voucher, depth)
            if quote is None:
                continue
            market_iv = self.bs.implied_vol_call(quote.mid, fair_spot, quote.strike, TIME_TO_EXPIRY)
            if market_iv is None:
                continue
            log_moneyness = math.log(quote.strike / fair_spot)
            spread = quote.ask - quote.bid
            option_quotes.append((quote, market_iv, log_moneyness, spread))

        if not option_quotes:
            return orders, 0.0

        smile_coeffs = self._fit_smile_curve(option_quotes, ann_vol)
        gross_exposure = sum(abs(state.position.get(symbol, 0)) for symbol in VOUCHERS)
        candidates: List[Tuple[float, OptionQuote, float, int]] = []

        for quote, market_iv, log_moneyness, spread in option_quotes:
            fair_iv = self._eval_smile(smile_coeffs, log_moneyness, ann_vol)
            fair = self.bs.price_call(fair_spot, quote.strike, fair_iv, TIME_TO_EXPIRY)
            position = state.position.get(quote.symbol, 0)
            iv_gap = market_iv - fair_iv
            score = abs(fair - quote.mid) + 140.0 * abs(iv_gap)
            candidates.append((score, quote, fair, position))

        for _, quote, fair, position in sorted(candidates, key=lambda item: item[0], reverse=True):
            remaining_exposure = max(0, self.max_option_gross - gross_exposure)
            if remaining_exposure <= 0:
                orders[quote.symbol] = []
                continue
            spread = quote.ask - quote.bid
            edge_buffer = max(2.0, 0.9 * spread, 0.018 * quote.mid)
            voucher_orders = self._trade_option(
                quote=quote,
                fair_value=fair,
                position=position,
                exposure_budget=remaining_exposure,
                edge_buffer=edge_buffer,
            )
            orders[quote.symbol] = voucher_orders
            gross_exposure += sum(abs(order.quantity) for order in voucher_orders)

        return orders, 0.0

    def _trade_delta_one(
        self,
        product: str,
        depth: OrderDepth,
        state_obj: ProductState,
        position: int,
        mean_window: int,
        momentum_window: int,
        signal_scale: float,
    ) -> List[Order]:
        fair = self._mid_price(depth)
        if fair is None:
            return []
        alpha = self._combined_alpha_signal(depth, state_obj, mean_window, momentum_window, signal_scale)
        fair += alpha
        return self._trade_from_fair_value(
            product=product,
            depth=depth,
            fair_value=fair,
            position=position,
            limit=POSITION_LIMITS[product],
            edge_buffer=1.0,
            size_cap=18,
        )

    def _combined_alpha_signal(
        self,
        depth: OrderDepth,
        state_obj: ProductState,
        mean_window: int,
        momentum_window: int,
        signal_scale: float,
    ) -> float:
        mid = self._mid_price(depth)
        if mid is None:
            return 0.0

        prices = state_obj.prices
        mean_reversion = 0.0
        if len(prices) >= mean_window:
            anchor = sum(prices[-mean_window:]) / mean_window
            mean_reversion = (anchor - mid) / max(1.0, anchor)

        momentum = 0.0
        if len(prices) >= momentum_window + 1:
            momentum = (prices[-1] - prices[-1 - momentum_window]) / max(1.0, prices[-1 - momentum_window])

        imbalance = self._order_book_imbalance(depth)
        combined = 1.6 * mean_reversion + 1.1 * imbalance + 0.8 * momentum
        return signal_scale * mid * combined

    def _trade_from_fair_value(
        self,
        product: str,
        depth: OrderDepth,
        fair_value: float,
        position: int,
        limit: int,
        edge_buffer: float,
        size_cap: int,
    ) -> List[Order]:
        orders: List[Order] = []
        best_bid = self._best_bid(depth)
        best_ask = self._best_ask(depth)
        if best_bid is None or best_ask is None:
            return orders

        if best_ask + edge_buffer < fair_value:
            buy_volume = min(abs(depth.sell_orders[best_ask]), size_cap, limit - position)
            if buy_volume > 0:
                orders.append(Order(product, best_ask, buy_volume))

        if best_bid - edge_buffer > fair_value:
            sell_volume = min(depth.buy_orders[best_bid], size_cap, limit + position)
            if sell_volume > 0:
                orders.append(Order(product, best_bid, -sell_volume))

        return orders

    def _trade_option(
        self,
        quote: OptionQuote,
        fair_value: float,
        position: int,
        exposure_budget: int,
        edge_buffer: float,
    ) -> List[Order]:
        orders: List[Order] = []
        limit = POSITION_LIMITS[quote.symbol]
        size_cap = max(4, min(25, int(abs(fair_value - quote.mid) / max(1.0, edge_buffer) * 8)))
        size_cap = min(size_cap, exposure_budget)
        if size_cap <= 0:
            return orders

        if quote.ask + edge_buffer < fair_value:
            buy_qty = min(quote.ask_volume, size_cap, limit - position)
            if buy_qty > 0:
                orders.append(Order(quote.symbol, quote.ask, buy_qty))

        if quote.bid - edge_buffer > fair_value:
            sell_qty = min(quote.bid_volume, size_cap, limit + position)
            if sell_qty > 0:
                orders.append(Order(quote.symbol, quote.bid, -sell_qty))

        return orders

    def _hedge_underlying(self, depth: OrderDepth, hedge_needed: int, current_position: int) -> Optional[Order]:
        if hedge_needed == 0:
            return None

        limit = POSITION_LIMITS[VELVETFRUIT_EXTRACT]
        if hedge_needed > 0:
            ask = self._best_ask(depth)
            if ask is None:
                return None
            qty = min(abs(depth.sell_orders[ask]), hedge_needed, limit - current_position, 35)
            if qty > 0:
                return Order(VELVETFRUIT_EXTRACT, ask, qty)
            return None

        bid = self._best_bid(depth)
        if bid is None:
            return None
        qty = min(depth.buy_orders[bid], -hedge_needed, limit + current_position, 35)
        if qty > 0:
            return Order(VELVETFRUIT_EXTRACT, bid, -qty)
        return None

    def _update_product_state(self, product_state: ProductState, price: float) -> None:
        if product_state.prices:
            last_price = product_state.prices[-1]
            ret = math.log(price / last_price)
            product_state.returns.append(ret)
            if product_state.ewma_var == 0.0:
                product_state.ewma_var = max(self.min_var, ret * ret)
            else:
                product_state.ewma_var = self.ewma_alpha * ret * ret + (1.0 - self.ewma_alpha) * product_state.ewma_var
            product_state.returns = product_state.returns[-80:]
        else:
            product_state.ewma_var = self.min_var
        product_state.prices.append(price)
        product_state.prices = product_state.prices[-80:]

    def _annualized_vol(self, product_state: ProductState) -> float:
        if product_state.ewma_var <= 0:
            return self.default_ann_vol
        tick_vol = math.sqrt(max(self.min_var, product_state.ewma_var))
        annualized = tick_vol * math.sqrt(252.0 * 10000.0)
        return max(0.08, min(1.50, annualized))

    def _fit_smile_curve(
        self,
        quotes: List[Tuple[OptionQuote, float, float, float]],
        fallback_vol: float,
    ) -> Tuple[float, float, float]:
        if len(quotes) < 3:
            return fallback_vol, 0.0, 0.0

        normal = [[0.0, 0.0, 0.0] for _ in range(3)]
        rhs = [0.0, 0.0, 0.0]
        for _, market_iv, x, spread in quotes:
            basis = [1.0, x, x * x]
            weight = 1.0 / max(1.0, spread)
            for i in range(3):
                rhs[i] += weight * basis[i] * market_iv
                for j in range(3):
                    normal[i][j] += weight * basis[i] * basis[j]

        normal[0][0] += self.smile_ridge
        normal[1][1] += self.smile_ridge
        normal[2][2] += self.smile_ridge
        rhs[0] += self.smile_ridge * fallback_vol
        return self._solve_3x3(normal, rhs, (fallback_vol, 0.0, 0.0))

    @staticmethod
    def _solve_3x3(matrix: List[List[float]], rhs: List[float], fallback: Tuple[float, float, float]) -> Tuple[float, float, float]:
        aug = [row[:] + [rhs_value] for row, rhs_value in zip(matrix, rhs)]
        n = 3
        for col in range(n):
            pivot = max(range(col, n), key=lambda row: abs(aug[row][col]))
            if abs(aug[pivot][col]) <= 1e-9:
                return fallback
            if pivot != col:
                aug[col], aug[pivot] = aug[pivot], aug[col]

            pivot_value = aug[col][col]
            for j in range(col, n + 1):
                aug[col][j] /= pivot_value

            for row in range(n):
                if row == col:
                    continue
                factor = aug[row][col]
                if abs(factor) <= 1e-12:
                    continue
                for j in range(col, n + 1):
                    aug[row][j] -= factor * aug[col][j]

        return aug[0][3], aug[1][3], aug[2][3]

    def _eval_smile(self, coeffs: Tuple[float, float, float], x: float, fallback_vol: float) -> float:
        base, linear, quad = coeffs
        fitted = base + linear * x + quad * x * x
        return max(0.05, min(1.80, 0.5 * fitted + 0.5 * fallback_vol))

    def _option_quote(self, symbol: str, depth: OrderDepth) -> Optional[OptionQuote]:
        bid = self._best_bid(depth)
        ask = self._best_ask(depth)
        if bid is None or ask is None:
            return None
        return OptionQuote(
            symbol=symbol,
            strike=STRIKES[symbol],
            mid=(bid + ask) / 2.0,
            bid=bid,
            ask=ask,
            bid_volume=depth.buy_orders[bid],
            ask_volume=abs(depth.sell_orders[ask]),
        )

    @staticmethod
    def _order_book_imbalance(depth: OrderDepth) -> float:
        if not depth.buy_orders or not depth.sell_orders:
            return 0.0
        bid = max(depth.buy_orders)
        ask = min(depth.sell_orders)
        bid_volume = max(0, depth.buy_orders[bid])
        ask_volume = abs(depth.sell_orders[ask])
        total = bid_volume + ask_volume
        if total == 0:
            return 0.0
        return (bid_volume - ask_volume) / total

    @staticmethod
    def _best_bid(depth: Optional[OrderDepth]) -> Optional[int]:
        if depth is None or not depth.buy_orders:
            return None
        return max(depth.buy_orders)

    @staticmethod
    def _best_ask(depth: Optional[OrderDepth]) -> Optional[int]:
        if depth is None or not depth.sell_orders:
            return None
        return min(depth.sell_orders)

    def _mid_price(self, depth: Optional[OrderDepth]) -> Optional[float]:
        bid = self._best_bid(depth)
        ask = self._best_ask(depth)
        if bid is None or ask is None:
            return None
        return (bid + ask) / 2.0

    @staticmethod
    def _load_state(raw: str) -> Dict[str, ProductState]:
        default_state = {"velvet": ProductState(), "hydrogel": ProductState()}
        if not raw:
            return default_state
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return default_state
        return {
            "velvet": ProductState.from_dict(payload.get("velvet", {})),
            "hydrogel": ProductState.from_dict(payload.get("hydrogel", {})),
        }

    @staticmethod
    def _dump_state(persisted: Dict[str, ProductState]) -> str:
        return json.dumps(
            {
                "velvet": persisted["velvet"].to_dict(),
                "hydrogel": persisted["hydrogel"].to_dict(),
            },
            separators=(",", ":"),
        )


def _demo_state() -> TradingState:
    return TradingState(
        timestamp=0,
        traderData="",
        order_depths={
            HYDROGEL_PACK: OrderDepth(buy_orders={995: 20}, sell_orders={1001: -20}),
            VELVETFRUIT_EXTRACT: OrderDepth(buy_orders={5090: 30}, sell_orders={5100: -30}),
            "VEV_4000": OrderDepth(buy_orders={1120: 10}, sell_orders={1132: -10}),
            "VEV_4500": OrderDepth(buy_orders={665: 10}, sell_orders={678: -10}),
            "VEV_5000": OrderDepth(buy_orders={255: 10}, sell_orders={266: -10}),
            "VEV_5100": OrderDepth(buy_orders={202: 10}, sell_orders={213: -10}),
            "VEV_5200": OrderDepth(buy_orders={157: 10}, sell_orders={167: -10}),
            "VEV_5300": OrderDepth(buy_orders={118: 10}, sell_orders={129: -10}),
        },
        position={HYDROGEL_PACK: 0, VELVETFRUIT_EXTRACT: 0, **{voucher: 0 for voucher in VOUCHERS}},
    )


if __name__ == "__main__":
    trader = Trader()
    demo = _demo_state()
    result, conversions, trader_data = trader.run(demo)
    print(result)
    print(conversions)
    print(trader_data)
