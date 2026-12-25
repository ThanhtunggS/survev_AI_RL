// Shared WsBotClient shim -> ../survev_bot_core/runtime/createWsBotClient.mjs
import { createWsBotClientClass } from "../survev_bot_core/runtime/createWsBotClient.mjs";
import { ExtensionBrainBridge } from "./ai/extensionBridge.mjs";
export const WsBotClient = createWsBotClientClass(ExtensionBrainBridge);
